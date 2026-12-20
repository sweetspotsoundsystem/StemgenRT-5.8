"""Evaluate one mixture-only Bass duplication decision per complete stereo file.

The offline decision never sees stem references or a description of the input.
All three thresholds share the same candidate waveform. The smaller thresholds
are successively stricter checks on the energy of the Bass estimation error.
"""
import math

import torch
from torch.nn import functional as F

from .bass_spectrum_agreement import FIRST_HIGH, HOP, RATE, WIDTH

THRESHOLDS = {"loose": .01, "strict": .001, "very_strict": .0001}
PRIMARY = "strict"
GAIN = .25
BATCH = 48


def _check_audio(mix, stems):
    if (mix.ndim != 2 or mix.shape[0] != 2 or mix.size(-1) < 1
            or stems.shape != (4, *mix.shape) or stems.device != mix.device
            or mix.dtype != torch.float32 or stems.dtype != mix.dtype):
        raise ValueError("Expected float32 stereo audio and four aligned stem images")


def _physical(mix, stems):
    d, b, v, o = stems
    return torch.isfinite(stems).all() & torch.isfinite(mix).all() & (o == mix - ((d + b) + v)).all()


def quarter(mix, stems):
    """Keep Bass samples intact, scale Drums and Vocals and recompute residual Other."""
    _check_audio(mix, stems)
    d, b, v, _ = stems
    d, v = GAIN * d, GAIN * v
    return torch.stack((d, b, v, mix - ((d + b) + v)))


def decide(frames, energy, bass_error, other, low_fraction):
    """Decide once using unnormalized squared norms over both channels."""
    if (type(frames) is not int or frames < 1 or low_fraction > 1.
            or any(type(x) not in (float, int) or not math.isfinite(x) or x < 0.
                   for x in (energy, bass_error, other, low_fraction))):
        raise ValueError("Invalid complete-file power measurements")
    eligible = energy >= 2 * frames * 1.e-5 and low_fraction >= .5 and other > .1 * energy
    return {name: eligible and bass_error <= limit * energy for name, limit in THRESHOLDS.items()}


def _framed(mix, start, count, device):
    # A center exactly at EOF must be omitted, including for an exact multiple of HOP.
    end = start + count * HOP
    left, right = max(0, start - HOP), min(end, mix.size(-1))
    block = mix[:, left:right].to(device=device, dtype=torch.float64)
    padded = F.pad(block, (left - start + HOP, end - right))
    return padded.unfold(-1, WIDTH, HOP)


def profile(mix, stems, device):
    """Stream the stereo power spectrum and the dry, error and Other energies."""
    _check_audio(mix, stems)
    frames = mix.size(-1)
    window = torch.hann_window(WIDTH, dtype=torch.float64, device=device)
    power = window.new_zeros(WIDTH // 2 + 1)
    norms = window.new_zeros(3)
    valid = torch.ones((), device=device, dtype=torch.bool)
    centers = 0
    for start in range(0, frames, BATCH * HOP):
        stop = min(start + BATCH * HOP, frames)
        count = (stop - start + HOP - 1) // HOP
        centers += count
        dry = mix[:, start:stop].to(device)
        images = stems[..., start:stop].to(device)
        valid.logical_and_(_physical(dry, images))
        error = dry.double() - images[1].double()
        norms += torch.stack((dry.double(), error, images[3].double())).square().sum((1, 2))
        chunk = _framed(mix, start, count, device)
        bands = torch.fft.rfft(window * chunk)
        power += (bands.real.square() + bands.imag.square()).sum((0, 1))
    if not bool(valid) or centers != (frames + HOP - 1) // HOP:
        raise ValueError("Nonfinite signal, inconsistent residual or missing analysis frame")
    power[1:-1] *= 2.
    low, total = torch.stack((power[:FIRST_HIGH].sum(), power.sum())).tolist()
    if not 0. <= low <= total * (1. + 1.e-12) or not math.isfinite(total):
        raise ArithmeticError("Inconsistent spectral energy")
    stats = dict(zip(("energy", "bass_error", "other"), norms.tolist(), strict=True))
    share = min(1., low / total) if total else 0.
    return dict(frames=frames, centers=centers, low=low, total=total, low_fraction=share,
                **stats, selected=decide(frames, **stats, low_fraction=share))


def mix_backing(bass, second, db, sign, device):
    """Scale only the backing. Preserve the original timing, channels and Bass."""
    if (type(db) is not int or db not in (-20, -30, -40) or type(sign) is not int
            or sign not in (-1, 1) or bass.ndim != 2 or bass.size(0) != 2 or bass.size(1) < 1
            or second.shape != bass.shape or bass.device != second.device
            or bass.dtype != torch.float32 or second.dtype != bass.dtype):
        raise ValueError("Invalid paired backing")
    energy = torch.zeros(2, dtype=torch.float64, device=device)
    for a, b in zip(bass.split(BATCH * HOP, dim=1), second.split(BATCH * HOP, dim=1), strict=True):
        energy += torch.stack((a.to(device), b.to(device))).double().square().sum((1, 2))
    if not bool((energy > 0.).all() & torch.isfinite(energy).all()):
        raise ValueError("Both sources must have positive finite energy")
    scale = (sign * 10. ** (db / 20.) * (energy[0] / energy[1]).sqrt()).float()
    if not bool(torch.isfinite(scale) & scale.ne(0.)):
        raise ArithmeticError("Unrepresentable backing scale")
    quiet = second * scale.to(second.device)
    return bass + quiet, quiet, scale.item()
