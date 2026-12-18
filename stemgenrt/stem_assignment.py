"""Teach the separator which output should carry each strong spectral component.

Only training sees the isolated instruments. No classifier, transform, new
parameter or additional audio block is needed for the streaming forward pass.
"""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F


SCHEMA = "dominant-stem-projection-v1"
SCALES = (1024, 4096)
OVERLAP = 4
TEMPERATURE = .25
MINIMUM = .50
CONFIDENT = .90
ACTIVITY = .01
BALANCE = .01
NOISE_FLOOR = 1.e-4
MIN_POWER = 1.e-10
WEIGHT = .75


def config():
    return dict(lengths=list(SCALES), overlap=OVERLAP, temperature=TEMPERATURE,
                minimum=MINIMUM, confident=CONFIDENT, activity=ACTIVITY, balance=BALANCE,
                relative_floor=NOISE_FLOOR, minimum_power=MIN_POWER, weight=WEIGHT,
                reference="dominant-complex-stereo", first_weighted_update=2)


def analysis(x, n):
    """One-sided Parseval coefficients from four sets of disjoint windows.

    The order groups frames by offset. The loss only uses sums over frames.
    Explicit slicing avoids an overlapping gather in the backward pass.
    """
    if (type(n) is not int or n not in SCALES or x.ndim != 4 or x.size(0) < 1
            or x.shape[1:3] != (4, 2) or x.size(-1) < n or x.size(-1) % n
            or x.dtype not in (torch.float32, torch.float64)):
        raise ValueError("Expected complete four-stem stereo blocks at a registered scale")
    hop = n // OVERLAP
    padded = F.pad(x, (n - hop, n - hop))
    parts = []
    for start in range(0, n, hop):
        count = (padded.size(-1) - start) // n
        block = padded[..., start:start + count*n]
        parts.append(block.reshape(*x.shape[:-1], count, n))
    frames = torch.cat(parts, dim=-2)
    ticks = torch.arange(n, device=x.device, dtype=x.dtype)
    window = torch.sin((ticks + .5) * (math.pi / n)) * math.sqrt(2. / OVERLAP)
    spec = torch.fft.rfft(frames * window, dim=-1, norm="ortho")
    # Double the energy of cells whose conjugates are not stored.
    mirror = x.new_full((n//2 + 1,), math.sqrt(2.))
    mirror[0] = mirror[-1] = 1.
    return spec * mirror


def targets(t):
    """Return fixed directions, probabilities and per-stem weights.

    The selected reference is the unique source with strictly more than
    half the joint stereo power. A tie contributes nothing. Confidence
    reaches one at 90%. The weakest instrument gates each whole frame
    continuously, reaching one at a 1% share of its reference energy.
    """
    if (t.ndim != 5 or t.size(0) < 1 or t.shape[1:3] != (4, 2)
            or min(t.shape[-2:]) < 1 or t.requires_grad
            or t.dtype not in (torch.complex64, torch.complex128)):
        raise ValueError("Expected detached complex stereo references")
    power = (t.real.square() + t.imag.square()).sum(2)
    total = power.sum(1, keepdim=True)
    peak = power.amax(1, keepdim=True)
    leading = power > MINIMUM * total
    confidence = ((peak / total.clamp_min(MIN_POWER) - MINIMUM)
                  / (CONFIDENT - MINIMUM)).clamp(0., 1.)
    levels = power.sum(-1, keepdim=True)
    active = levels.amin(1, keepdim=True) / (
        ACTIVITY * levels.sum(1, keepdim=True)).clamp_min(MIN_POWER)
    weights = power * leading * confidence * active.clamp_max(1.)
    # Normalize separately for each passage and each dominant instrument.
    # Silent stems have zero mass. A small floor limits rare-cell gradients.
    scale = total.sum((-1, -2), keepdim=True) * BALANCE
    norm = weights.sum((-1, -2), keepdim=True) + scale
    mass = (weights / norm.clamp_min(MIN_POWER)).sum(1)
    direction = (t * leading.unsqueeze(2)).sum(1, keepdim=True)
    floor = NOISE_FLOOR * total.mean(-1, keepdim=True)
    direction = direction / (TEMPERATURE * (total + floor).clamp_min(MIN_POWER)).unsqueeze(2)
    truth = scores(t, direction)
    return direction, truth, mass


def scores(z, direction):
    """Real stereo inner product, preserving polarity and relative phase."""
    return ((z.real * direction.real) + (z.imag * direction.imag)).sum(2)


def compare(prediction, reference):
    """KL divergence between source allocations on the same fixed direction."""
    if (prediction.shape != reference.shape or prediction.device != reference.device
            or prediction.dtype != reference.dtype):
        raise ValueError("Allocation spectra must match")
    direction, teacher, mass = targets(reference)
    actual = scores(prediction, direction)
    fixed = teacher.log_softmax(dim=1)
    divergence = (fixed.exp() * (fixed - actual.log_softmax(dim=1))).sum(1)
    return (mass * divergence.clamp_min(0.)).sum((-2, -1)).mean() / 4.


def objective(estimate, reference):
    """Add to the existing waveform, remix and isolation losses on music only."""
    if (estimate.shape != reference.shape or estimate.device != reference.device
            or estimate.dtype != reference.dtype or reference.requires_grad):
        raise ValueError("Expected aligned estimates and fixed references")
    losses = [compare(analysis(estimate, n), analysis(reference, n)) for n in SCALES]
    return torch.stack(losses).mean()
