"""Expose low-frequency interference between drums and bass during training.

For each labelled stereo recording, choose two small delays for its bass
stem alone. Preserve the rest of its mix, including any residual. Each
remix has its own causal history. Neither the selector nor the losses run
in the streaming separator.
"""
import math

import torch
from torch.nn import functional as F

from . import stem_extension as prefix
from .stem_extension import PRE, STOP, TARGET, STEPS, address, coverage, rebuild

SCHEMA = "bass-timing-contrast-v1"
RATE, CUTOFF, FFT = 44100, 250, 131072
QUANTUM, MAXIMUM, GAP = 32, 1024, 128
FRAME, FLOOR, MIN_POWER = 4096, .01, 1.e-10
DIRECT, CONTRAST, ALIGNMENT = .5, 1., .5
EMPHASIS = 8.
COLUMNS = prefix.COLUMNS + (
    "delay_a_high", "delay_a_low", "delay_b_high", "delay_b_low",
    "score_a_high", "score_a_low", "score_b_high", "score_b_low",
    "original_a", "original_b", "remix_loss", "contrast_loss", "alignment_loss",
    "ordinary_contrast", "remix_contrast", "joint_reference", "bass_motion", "drum_motion",
    "focus_start_a", "focus_start_b")


def config():
    return prefix.config() | dict(
        method=SCHEMA, first_augmented_update=2, rate=RATE, below_hz=CUTOFF,
        selector_fft=FFT, selector_dc=False, selector_dtype="float64",
        selector="max-gap-normalized-correlation", minimum_delay=QUANTUM,
        activity="strongest-harmonic-mean-below-cutoff", drum_emphasis=EMPHASIS,
        activity_tie="aligned-first", full_frames_only=True,
        delay_increment=QUANTUM, maximum_delay=MAXIMUM, minimum_gap=GAP,
        tie_break="first-high-last-low", stem_index=1, padding="silence-on-left",
        examples_per_batch=11, original_rows=[0, 2], companions=[[7, 8], [9, 10]],
        frame=FRAME, overlap=2, window="half-sample-sine", loss_dc=True,
        relative_floor=FLOOR, minimum_power=MIN_POWER, direct_weight=DIRECT,
        contrast_weight=CONTRAST, alignment_weight=ALIGNMENT,
        loss_scales=[4., 8., 4.], alignment_length=TARGET-MAXIMUM, logged=list(COLUMNS))


def augmented(step):
    if type(step) is not int or not 1 <= step <= STEPS:
        raise ValueError("Invalid update for the timing experiment")
    return step > 1


def active_window(t):
    """Emphasize a 4,096-sample region with substantial low-frequency energy in both stems.

    Rank the 31 complete windows by the harmonic mean of their two
    low-band powers. Break ties in favor of the first aligned window,
    then the first half-aligned window. Partial edges are ineligible.
    """
    x = t[:, :2, :, PRE:].double()
    a, b = low_power(x).unbind(1)
    weight = 2.*(a*b)/(a+b).clamp_min(MIN_POWER)
    hop = FRAME//2
    starts = torch.cat((torch.arange(0, TARGET, FRAME, device=t.device),
                        torch.arange(-hop, TARGET, FRAME, device=t.device)))
    complete = (starts>=0) & (starts+FRAME<=TARGET)
    best = weight.masked_fill(~complete[None], -1.).argmax(1)
    first = starts.index_select(0, best)
    ticks = torch.arange(TARGET, dtype=x.dtype, device=t.device)[None]-first[:, None]+.5
    emphasis = torch.sin(ticks*(math.pi/FRAME)).square()*((ticks>0.) & (ticks<FRAME))
    return first, emphasis


def lag_scores(t, *, return_positions=False):
    """Evaluate every offset without wrapping any training samples.

    Use the scored drums and include the preceding 1,024 bass samples.
    Zero-pad both to 131,072 samples. Measure the inner product of the
    two band-limited vectors with one common norm per song. A positive
    lag compares drums at n to bass at n-lag. Padding keeps the delayed
    waveforms within the analysis interval. This FFT only ranks shifts.
    """
    if (t.shape != (2, 4, 2, STOP) or t.requires_grad
            or t.dtype not in (torch.float32, torch.float64)):
        raise ValueError("Expected two fixed four-stem stereo prefixes")
    first, win = active_window(t)
    emphasized = t[:, 0, :, PRE:].double()*(1.+EMPHASIS*win[:, None])
    drum = F.pad(emphasized, (MAXIMUM, 0))
    bass = t[:, 1, :, PRE-MAXIMUM:]
    waves = torch.stack((drum, bass), 1).double()
    z = torch.fft.rfft(waves, n=FFT, dim=-1, norm="ortho")
    stop = (FFT*CUTOFF + RATE-1)//RATE
    z = z[..., :stop].clone()
    z[..., 0] = 0.
    product = (z[:, 0] * z[:, 1].conj()).sum(1)
    dot = torch.fft.irfft(product, n=FFT, dim=-1, norm="forward")
    energy = 2.*(z.real.square()+z.imag.square()).sum((-1, -2))
    denominator = energy.sqrt().prod(1, keepdim=True).clamp_min(MIN_POWER)
    scores = (dot[:, :MAXIMUM+1:QUANTUM]/denominator).clamp(-1., 1.)
    return (scores, first.tolist()) if return_positions else scores


def select(scores):
    """Pick the widest signed contrast subject to a minimum time difference."""
    count = MAXIMUM//QUANTUM
    if (scores.shape != (2, count+1) or scores.dtype != torch.float64
            or scores.requires_grad or not torch.isfinite(scores).all()
            or scores.abs().max() > 1.):
        raise ValueError("Invalid low band correlations")
    lags = torch.arange(1, count+1, device=scores.device)*QUANTUM
    allowed = (lags[:, None]-lags.flip(0)[None]).abs() >= GAP
    positive = scores[:, 1:]
    spread = positive[:, :, None]-positive.flip(1)[:, None, :]
    index = spread.masked_fill(~allowed, -torch.inf).flatten(1).argmax(1)
    slots = torch.stack((index//count+1, count-index%count), 1)
    chosen = scores.gather(1, slots)
    return (slots*QUANTUM).tolist(), chosen.flatten().tolist()+scores[:, 0].tolist()


def check_delays(delays):
    if (not isinstance(delays, list) or len(delays) != 2
            or any(not isinstance(row, list) or len(row) != 2 for row in delays)
            or any(type(v) is not int or not QUANTUM <= v <= MAXIMUM or v%QUANTUM
                   for row in delays for v in row)
            or any(abs(x-y) < GAP for x, y in delays)):
        raise ValueError("Expected two different bass offsets per song on the grid")


def companions(audio, t, delays):
    """Rebuild labels and the single input from earlier real bass samples."""
    check_delays(delays)
    if (audio.shape != (2, 2, STOP) or t.shape != (2, 4, 2, STOP)
            or t.dtype not in (torch.float32, torch.float64) or audio.dtype != t.dtype
            or t.device != audio.device or audio.requires_grad or t.requires_grad):
        raise ValueError("Invalid labelled stereo recordings")
    moved = torch.stack([F.pad(t[i, 1, :, :-d], (d, 0))
                         for i, row in enumerate(delays) for d in row])
    target = t[..., PRE:].repeat_interleave(2, dim=0)
    target[:, 1] = moved[..., PRE:]
    backing = (audio-t[:, 1]).repeat_interleave(2, dim=0)
    return backing+moved, target.unflatten(0, (2, 2))


def training_batch(audio, t, step):
    if (audio.shape != (7, 2, STOP) or audio.requires_grad or audio.dtype != torch.float32
            or t.shape != (2, 4, 2, STOP) or t.device != audio.device
            or t.dtype != audio.dtype or t.requires_grad):
        raise ValueError("Expected seven fixed views and two ordinary stereo labels")
    if not augmented(step):
        return audio, None
    grid, windows = lag_scores(t, return_positions=True)
    shifts, scores = select(grid)
    extra, labels = companions(audio[:4:2], t, shifts)
    return torch.cat((audio, extra)), (labels, shifts, scores, windows)


def low_power(x):
    """Return mean square energy below 250 Hz in each overlapped frame.

    The two disjoint passes avoid overlapping gradients. Every real sample
    has unit total squared window weight. Include both edge half-frames.
    """
    if (x.shape[-2:] != (2, TARGET) or x.dtype not in (torch.float32, torch.float64)):
        raise ValueError("Expected a scored stereo interval")
    half = FRAME//2
    edges = F.pad(x, (half, half))
    frames = torch.cat([z.unflatten(-1, (-1, FRAME)) for z in (x, edges)], -2)
    k = torch.arange(FRAME, dtype=x.dtype, device=x.device)
    window = torch.sin((k+.5)*(math.pi/FRAME))
    stop = (FRAME*CUTOFF+RATE-1)//RATE
    z = torch.fft.rfft(frames*window, norm="ortho")[..., :stop]
    p = z.real.square()+z.imag.square()
    return (p[..., 0]+2.*p[..., 1:].sum(-1)).sum(-2)/FRAME


def energy(x):
    return x.square().mean((-1, -2))


def alignment(full, pair, delays):
    """Compare drum estimates at the same times and bass at the same source samples."""
    check_delays(delays)
    n = TARGET-MAXIMUM
    drum = energy(pair[:, :, 0, :, -n:]-full[:, None, 0, :, -n:])
    back = torch.stack([pair[i, j, 1, :, d:d+n] for i, row in enumerate(delays)
                        for j, d in enumerate(row)]).unflatten(0, (2, 2))
    bass = energy(back-full[:, None, 1, :, :n])
    return torch.stack((drum, bass), 2)


def terms(full, pair, t, labels, delays):
    shape = (2, 4, 2, TARGET)
    if (t.shape != shape or full.shape != shape or t.requires_grad or labels.requires_grad
            or labels.shape != (2, *shape) or pair.shape != labels.shape
            or t.dtype not in (torch.float32, torch.float64)
            or any(x.dtype != t.dtype or x.device != t.device for x in (full, pair, labels))):
        raise ValueError("Incomplete timing comparison")

    error = pair-labels
    reference = torch.cat((t[:, None, :2], labels[:, :, :2]), 1)
    err = torch.cat(((full-t)[:, None, :2], error[:, :, :2]), 1)
    # Projection onto (drums - bass) / sqrt(2). A shared error cancels.
    difference = low_power(err[:, :, 0]-err[:, :, 1])*.5
    joint = low_power(reference).sum(2)
    floor = FLOOR*energy(t).sum(1)[:, None, None]
    scale = (joint+floor).clamp_min(MIN_POWER)
    relative = torch.log1p(8.*difference/scale)
    contrast = .5*(relative[:, 0].mean()+relative[:, 1:].mean())

    power = energy(labels)
    direct_scale = (power+FLOOR*power.sum(2, keepdim=True)).clamp_min(MIN_POWER)
    direct = torch.log1p(4.*energy(error)/direct_scale).mean()
    drift = alignment(full, pair, delays)
    source_scale = (energy(t[:, :2])[:, None]+floor).clamp_min(MIN_POWER)
    motion = torch.log1p(4.*drift/(2.*source_scale)).mean()
    with torch.no_grad():
        logged = torch.stack((direct, contrast, motion, difference[:, 0].mean(),
                              difference[:, 1:].mean(), joint.mean(),
                              drift[:, :, 1].mean(), drift[:, :, 0].mean()))
    return DIRECT*direct+CONTRAST*contrast+ALIGNMENT*motion, logged


def additional(y, ordinary, details, step):
    """Return the seven original rows separately from the extra objective."""
    extra = augmented(step)
    if (extra != (details is not None) or y.shape != (11 if extra else 7, 4, 2, TARGET)
            or ordinary.shape != (2, 4, 2, TARGET) or ordinary.requires_grad
            or y.dtype != ordinary.dtype or y.device != ordinary.device
            or y.dtype not in (torch.float32, torch.float64)):
        raise ValueError("Invalid timing batch")
    if not extra:
        return y, None, [0.]*(len(COLUMNS)-len(prefix.COLUMNS))
    labels, shifts, scores, windows = details
    cost, recorded = terms(y[:4:2], y[7:].unflatten(0, (2, 2)), ordinary, labels, shifts)
    values = [float(d) for row in shifts for d in row]+scores+recorded.tolist()
    return y[:7], cost, values+[float(w) for w in windows]


def check_log(step, which, values):
    if (not isinstance(values, list) or len(values) != len(COLUMNS)
            or any(type(v) is not float or not math.isfinite(v) for v in values)):
        raise ArithmeticError("Incomplete timing statistics")
    prefix.check_log(which, values[:2])
    if not augmented(step):
        if any(values[2:]):
            raise ArithmeticError("The first update must preserve the entire control")
        return
    offsets, scores = values[2:6], values[6:12]
    if (not all(v.is_integer() for v in offsets)
            or max(map(abs, scores)) > 1. or scores[0] < scores[1] or scores[2] < scores[3]
            or min(values[12:]) < 0.
            or any(w%(FRAME//2) or not 0. <= w <= TARGET-FRAME for w in values[-2:])):
        raise ArithmeticError("Incorrect timing statistics")
    try:
        a, b, c, d = map(int, offsets)
        check_delays([[a, b], [c, d]])
    except ValueError as exc:
        raise ArithmeticError("Incorrect recorded shifts") from exc
