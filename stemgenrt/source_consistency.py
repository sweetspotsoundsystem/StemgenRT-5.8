"""Physically labelled waveform changes for the Bass specialist and its matched control."""
import torch
from torch.nn import functional as F

from . import stem_swap, sustain_match
from .joint_residual_training import check_track, read_audio


def polarity_views(media, warm):
    """Invert each source independently while the original recorded backing stays fixed."""
    mix, bass, drums = (media[k] for k in ("mixture", "bass", "drums"))
    if mix.ndim != 2 or mix.shape[0] != 2 or mix.shape != drums.shape or bass.shape != mix.shape:
        raise ValueError("Require aligned stereo Drums, Bass and mixture")
    if not 0 < warm < mix.shape[-1] or warm % stem_swap.HOP or mix.shape[-1] % stem_swap.HOP:
        raise ValueError("Require a hop-aligned warmup and scored interval")
    waves = torch.stack((mix, mix - 2 * drums, mix - 2 * bass, (mix - 2 * drums) - 2 * bass))
    common = (.95 / waves.abs().amax().clamp_min(1e-12)).clamp_max(1.)
    truth = torch.stack((bass, bass, -bass, -bass))
    return waves * common, truth[..., warm:] * common, float(common)


def render_bass(child, waves, warm, *, block=None):
    """Prime the recurrent state and retain its gradient across all scored chunks."""
    if block is not None and (type(block) is not int or block < stem_swap.HOP or block % stem_swap.HOP):
        raise ValueError("The streaming block must contain a positive whole number of hops")
    with torch.no_grad():
        state = None
        for part in waves[..., :warm].split(block or warm, dim=-1):
            state = child.render(part, state).state
    scored = waves[..., warm:]
    padded = F.pad(scored, (0, stem_swap.HOP))
    outputs = []
    for start in range(0, padded.shape[-1], block or padded.shape[-1]):
        part = padded[..., start:start+(block or padded.shape[-1])]
        response = child.render(part, state)
        state = response.state
        first = max(0, stem_swap.HOP-start)
        physical = max(0, start-stem_swap.HOP)
        length = part.shape[-1]-first
        if not torch.equal(response.delayed_mixture[..., first:], scored[..., physical:physical+length]):
            raise ArithmeticError("Bass prediction and physical waveform are misaligned")
        outputs.append(response.deployed[:, 0, :, first:])
    return torch.cat(outputs, dim=-1)


def inputs(plan, tracks, address, seen):
    track = tracks[address["id"]]
    check_track(track, address)
    warm = plan["warmup_samples"]
    if plan["method"] == "sustain":
        clips = [read_audio(track, at, plan, seen) for at in address["offsets"]]
        measured, masks = sustain_match.reference_pair(*clips, warm)
        pair = address["pair"]
        if measured is None or dict(indices=pair["indices"], **measured) != pair:
            raise ValueError("Sustained-note references differ from their registration")
        first, second = clips[::-1] if address["reverse"] else clips
        all_waves, labels, gain = sustain_match.balanced_crossing(first, second, pair, warm)
        waves, truth = all_waves[:4], labels[:4, 1]
        fixed = first["bass"] * pair["bass_gain"] * gain
        active = torch.from_numpy(masks["bass_sustain"].repeat(stem_swap.HOP))
    elif plan["method"] == "polarity":
        first = read_audio(track, address["offset"], plan, seen)
        waves, truth, gain = polarity_views(first, warm)
        fixed = first["bass"] * gain
        active = torch.ones(truth.shape[-1], dtype=torch.bool)
    else:
        raise ValueError("Unknown Bass source transformation")
    guard = address["guard"]
    if guard == "bass_solo":
        auxiliary, target = fixed, fixed[..., warm:]
    elif guard == "bass_absent":
        auxiliary, target = waves[0] - fixed, torch.zeros_like(fixed[..., warm:])
    else:
        raise ValueError("Unknown Bass guard")
    return torch.cat((waves, auxiliary[None])), torch.cat((truth, target[None])), active, gain


POLARITY_COMPONENTS = ("constant", "drums_sign", "sign_interaction", "bass_sign_error")


def polarity_components(values):
    """Separate the four orthogonal responses to reversing the signs of two independent stems."""
    if len(values) != 4:
        raise ValueError("Require four Bass predictions ordered by Drums sign within Bass sign")
    a,b,c,d = values.double().unbind()
    return (a+b+c+d)/4, (a-b+c-d)/4, (a-b-c+d)/4, (a+b-c-d)/4


def contrast_energy(output, active, method):
    """Measure error in the exact relationship between the four Bass outputs."""
    selected = output[:4, :, active].double()
    if method == "sustain":
        same = torch.stack((selected[1]-selected[0], selected[3]-selected[2]))
        return same.square().mean()
    if method != "polarity":
        raise ValueError("Unknown source transformation")
    # A sign-correct Bass estimate has only the Bass-odd coefficient in the four-cell transform.
    forbidden = torch.stack(polarity_components(selected)[:3])
    return forbidden.square().mean()


def loss_terms(output, truth, active, method, scales):
    ordinary = (output.double()-truth.double()).square().mean((-1,-2)) / scales
    supervised = .65 * ordinary[:4].mean() + .35 * ordinary[4]
    return supervised, contrast_energy(output, active, method)
