"""Offline diagnostic using the low-frequency shares of a dry block and an estimated stem."""
import torch
from torch.nn import functional as F

from .rhythm_sum import pack

LENGTH = 132352
RATE = 44100
WIDTH = 8192
HOP = 4096
EDGE = 512
CUTOFF = 250
FIRST_HIGH = (CUTOFF * WIDTH + RATE - 1) // RATE
MIN_ENERGY = 2 * LENGTH * 1.e-5
ARMS = ("dry", "estimate", "both", "strong", "flat_dry")


def spectrum(signals):
    """One-sided stereo power with the same endpoint windows as the reference audit."""
    if (signals.ndim != 3 or signals.shape[1:] != (2, LENGTH) or not signals.size(0)
            or signals.dtype != torch.float32 or not torch.isfinite(signals).all()):
        raise ValueError("Expected finite stereo blocks on the exact scoring grid")
    padded = F.pad(signals.double(), (HOP, HOP))
    framed = padded.unfold(-1, WIDTH, HOP)
    window = torch.hann_window(WIDTH, dtype=torch.float64, device=signals.device)
    bins = torch.fft.rfft(framed * window)
    power = bins.abs().square().sum((1, 2))
    power[:, 1:-1] *= 2.
    total = power.sum(-1)
    low = power[:, :FIRST_HIGH].sum(-1)
    fraction = torch.where(total > 0., low / total.clamp_min(1.e-250), 1.)
    if not torch.isfinite(fraction).all() or (fraction < 0.).any() or (fraction > 1. + 1.e-12).any():
        raise ArithmeticError("Invalid power share")
    return fraction.clamp_max(1.)


def decisions(power, dry_share, estimated_share):
    """The value for a silent estimate is one, so that silence cannot trigger its own warning."""
    if (power.ndim != 1 or not power.numel() or any(a.shape != power.shape or a.dtype != torch.float64
            or a.device != power.device or not torch.isfinite(a).all() or (a < 0.).any()
            for a in (power, dry_share, estimated_share)) or (dry_share > 1.).any() or (estimated_share > 1.).any()):
        raise ValueError("Invalid decision data")
    active = power >= MIN_ENERGY
    dry = active & (dry_share < .5)
    estimate = active & (estimated_share < .5)
    return dict(dry=dry, estimate=estimate, both=dry & estimate, strong=dry & estimate, flat_dry=dry)


def describe(x, sources):
    if (x.ndim != 3 or x.shape[1:] != (2, LENGTH) or not x.size(0)
            or sources.shape != (x.size(0), 4, 2, LENGTH) or x.dtype != torch.float32
            or sources.dtype != x.dtype or sources.device != x.device or not torch.isfinite(sources).all()):
        raise ValueError("Expected the dry stereo signal and four aligned stem images")
    d, b, v, o = sources.unbind(1)
    if not torch.equal(o, x - ((d + b) + v)):
        raise ValueError("Need exact five-call residual")
    power = x.double().square().sum((1, 2))
    dx, by = spectrum(torch.cat((x, b), 0)).chunk(2, dim=0)
    return dx, by, decisions(power, dx, by)


def transfer(x, sources, flags, arm):
    if arm not in ARMS or flags.dtype != torch.bool or flags.shape != (x.size(0),) or flags.device != x.device:
        raise ValueError("Unexpected rule or condition mask")
    d, b, v, _ = sources.unbind(1)
    if arm == "flat_dry":
        taper = torch.ones(1, dtype=torch.float64, device=x.device)
    else:
        t = torch.arange(LENGTH, dtype=torch.float64, device=x.device)
        fraction = (torch.minimum(t, LENGTH - 1 - t) / EDGE).clamp_max(1.)
        taper = .5 - .5 * torch.cos(torch.pi * fraction)
    amount = .75 if arm == "strong" else .5
    gain = 1. - flags[:, None, None].double() * (amount * taper)
    result = pack(x, d, (gain * b.double()).float(), v)
    if (not torch.isfinite(result).all() or (result[:, 1].abs() > b.abs()).any()
            or not torch.equal(result[:, (0, 2)], sources[:, (0, 2)])
            or not torch.equal(result[:, 3], x - ((d + result[:, 1]) + v))
            or not torch.equal(result[~flags], sources[~flags])):
        raise ArithmeticError("Invalid gain, residual or unchanged block")
    return result


def apply_blocks(dry, estimates, arm="both"):
    """Apply the research rule to complete blocks at a caller-specified origin. Leave the tail alone."""
    if (dry.ndim != 3 or dry.shape[1] != 2 or not dry.size(0) or not dry.size(-1)
            or estimates.shape != (dry.size(0), 4, 2, dry.size(-1)) or arm not in ARMS
            or estimates.device != dry.device or estimates.dtype != torch.float32 or dry.dtype != torch.float32):
        raise ValueError("Need aligned stereo images")
    out = estimates.clone()
    end = dry.size(-1) // LENGTH * LENGTH
    for start in range(0, end, LENGTH):
        span = slice(start, start + LENGTH)
        x, y = dry[..., span], estimates[..., span]
        _, _, tests = describe(x, y)
        out[..., span] = transfer(x, y, tests[arm], arm)
    tail = estimates[..., end:]
    d, b, v, o = tail.unbind(1)
    if not torch.isfinite(tail).all() or not torch.equal(o, dry[..., end:] - ((d + b) + v)):
        raise ValueError("Invalid terminal images")
    return out
