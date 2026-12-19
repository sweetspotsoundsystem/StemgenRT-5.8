"""Use two lead-ins for the same music during GPU training.

Only the input before the supervised passage changes. Each estimate is
computed from one stereo signal. References choose the lower-error view
independently for each of three orthogonal fader contrasts. At deployment
there is a single render, with no reference, cut signal or reset policy.
"""
import math

import torch


SCHEMA = "matched-incoming-contrasts-v1"
STEPS = 2240
WARM = 88064
LENGTH = 65536
HOP = 128
SECTION = 4096
SPLICES = (0, 441, 4410, 22050)
FLOOR = .01
EPS = 1.e-10
WEIGHT = .75
SHARE = .5
COLUMNS = ("reconstruction", "transfer", "confidence", "original_better",
           "alternate_better", "original_error", "alternate_error", "disagreement")


def config():
    return dict(method=SCHEMA, first_augmented_update=2, warmup=WARM, samples=LENGTH,
                hop=HOP, frame=SECTION, splice_samples=list(SPLICES), frame_floor=FLOOR,
                minimum_power=EPS, weight=WEIGHT, transfer_share=SHARE,
                direction="lower-error-to-higher-error", target="detached",
                normalizer="one-reference-level-per-section", inputs_per_updated_batch=8,
                axes=["drums-bass", "vocals-other", "rhythm-rest"], logs=list(COLUMNS))


def assignment(step):
    """One appearance of each input and duration combination every eight steps.

    Step one retains the exact seven-input optimizer control. Within 128
    groups each combination visits every sub-hop offset exactly once.
    """
    if type(step) is not int or not 1 <= step <= STEPS:
        raise ValueError("Expected a one-based step on the complete schedule")
    group, slot = divmod(step - 1, 8)
    address = (5*slot + 3*group) % 8
    offset = (73*group + 17*address) % HOP
    return address % 2, SPLICES[address // 2], offset


def splice(input_pair, index, duration, offset):
    """Replace the history, ending the blend before the common scored suffix.

    The weights are shared by both stereo channels. The final offset counts
    samples of unmodified incoming audio just before the scored passage.
    """
    if (input_pair.shape != (2, 2, WARM + LENGTH)
            or input_pair.dtype not in (torch.float32, torch.float64)
            or input_pair.requires_grad or type(index) is not int or index not in (0, 1)
            or type(duration) is not int or duration not in SPLICES
            or type(offset) is not int or not 0 <= offset < HOP):
        raise ValueError("Expected two complete stereo inputs and a registered splice")
    new, old = input_pair[index], input_pair[1-index]
    end = WARM - offset
    start = end - duration
    if not duration:
        return torch.cat((old[:, :end], new[:, end:]), -1)
    phase = torch.arange(1, duration+1, dtype=new.dtype, device=new.device)
    angle = phase * (math.pi / (2*(duration+1)))
    both = old[:, start:end]*torch.cos(angle) + new[:, start:end]*torch.sin(angle)
    return torch.cat((old[:, :start], both, new[:, end:]), -1)


def training_batch(audio, step):
    """Retain the exact first seven rows and the whole first update."""
    if (audio.shape != (7, 2, WARM+LENGTH) or audio.dtype != torch.float32
            or audio.requires_grad):
        raise ValueError("Expected the complete blend batch")
    indices = assignment(step)
    if step == 1:
        return audio
    extra = splice(audio[:4:2], *indices)
    return torch.cat((audio, extra[None]), 0)


def axes(x):
    """Remove the common direction. The remaining three axes have unit length."""
    if x.shape != (4, 2, LENGTH) or x.dtype not in (torch.float32, torch.float64):
        raise ValueError("Expected four stereo sources")
    d, b, v, o = x.unbind(0)
    r = 1./math.sqrt(2.)
    return torch.stack(((d-b)*r, (v-o)*r, ((d+b)-(v+o))*.5))


def energy(x):
    if x.ndim != 3 or x.shape[1:] != (2, LENGTH):
        raise ValueError("Expected aligned channels")
    return x.reshape(x.size(0), 2, LENGTH//SECTION, SECTION).square().mean((1, 3))


def contrasts(original, changed, truth):
    """Build the detached decision and return both differentiable loss terms.

    For errors a and b with squared norm of a larger than that of b,
    2 a·(a-b) = |a|² - |b|² + |a-b|² is positive. Moving the worse
    contrast toward the detached better one is therefore a descent
    direction in that output coordinate. Network updates need not have
    this property after propagation through the shared parameters.
    """
    if (truth.requires_grad or original.dtype != truth.dtype or changed.dtype != truth.dtype
            or original.device != truth.device or changed.device != truth.device):
        raise ValueError("Expected aligned estimates and fixed references")
    a, b, t = axes(original), axes(changed), axes(truth)
    power = energy(truth).mean(0, keepdim=True)
    level = (power + FLOOR*power.mean()).clamp_min(EPS)
    ordinary, alternate = energy(a-t), energy(b-t)
    with torch.no_grad():
        direction = ordinary < alternate
        confidence = (ordinary-alternate).abs() / (ordinary+alternate+FLOOR*level)
    residual = torch.where(direction[:, None, :, None],
                           (b-a.detach()).reshape(3, 2, -1, SECTION),
                           (a-b.detach()).reshape(3, 2, -1, SECTION))
    gap = energy(residual.reshape(3, 2, LENGTH))
    direct = torch.log1p(4.*alternate/level).mean()
    transfer = (confidence*torch.log1p(4.*gap/level)).mean()
    with torch.no_grad():
        details = torch.stack((direct, transfer, confidence.mean(),
            direction.to(a.dtype).mean(), (ordinary>alternate).to(a.dtype).mean(),
            ordinary.mean(), alternate.mean(), gap.mean()))
    return direct, transfer, details


def additional(y, ordinary, step):
    index, _, _ = assignment(step)
    if (y.shape != (7 + int(step > 1), 4, 2, LENGTH) or ordinary.shape != (2, 4, 2, LENGTH)
            or y.dtype not in (torch.float32, torch.float64) or ordinary.requires_grad
            or y.device != ordinary.device or y.dtype != ordinary.dtype):
        raise ValueError("Incorrect matched-history output or target")
    if step == 1:
        return None, [0.]*len(COLUMNS)
    direct, transfer, stats = contrasts(y[2*index], y[-1], ordinary[index])
    values = stats.tolist()
    check_log(step, values)
    return WEIGHT*((1.-SHARE)*direct+SHARE*transfer), values


def check_log(step, values):
    assignment(step)
    if (len(values) != len(COLUMNS)
            or any(type(x) not in (int, float) or not math.isfinite(x) or x < 0. for x in values)
            or any(v > 1. for v in values[2:5]) or sum(values[3:5]) > 1.000001
            or (step == 1 and any(values))):
        raise ValueError("Invalid matched-history measurements")
