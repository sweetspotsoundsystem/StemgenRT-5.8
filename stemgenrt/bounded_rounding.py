"""Continue a rejected float32 correction while preserving every previous acceptance.

Only the failed blocks of the one-step repair are eligible. Compare repeated
adjacent-value steps with a step that uses the measured energy excess.
"""
import torch

from . import residual_rounding as prior

bounds = prior.bounds
ROUNDS = 8
CAP = 2. ** -20
MODES = ("repeat", "normal")
PRIMARY = "normal"


def _first(dry, released, candidate):
    """Reconstruct the original first proposal with its original reduction order."""
    b, offsets, radii, delta, gain = bounds._direction_and_limit(dry, released, candidate)
    x = dry[:, None].double()
    power = bounds._energy(x)
    component = (b * x).sum((-1, -2), keepdim=True) / power.clamp_min(1.e-300)
    anchor = component * x
    step = gain * delta
    denominator = power + bounds._energy(b).sum(1, keepdim=True)
    amount = (bounds._energy(step).sum(1, keepdim=True) / denominator.clamp_min(1.e-300)).sqrt()
    margin = amount.clamp(max=prior.original.MAX_RETREAT) * prior.original.MULTIPLIERS[0]
    direction = (1. - margin) * step + margin * (anchor - b)
    return bounds._restore(dry, b, direction, 1.), b, offsets, radii


def _advance(estimate, move):
    """Take at least one representable step where a nonzero change was requested."""
    aimed = (estimate.double() + move).float()
    towards = torch.where(move > 0., float("inf"), torch.where(move < 0., -float("inf"), estimate))
    rounded = torch.where((aimed == estimate) & (move != 0.), torch.nextafter(estimate, towards), aimed)
    return torch.where(torch.isfinite(rounded), rounded, estimate)


def normal_step(dry, proposal, b, offsets, radii):
    """Move along the failed constraints, accounting for the subtraction that produces Other."""
    diff = proposal.double() - b
    normal = torch.zeros_like(diff)
    for off, radius in zip(offsets, radii, strict=True):
        centered = off + diff
        energy = bounds._energy(centered)
        product = (diff * (off + centered)).sum((-1, -2), keepdim=True)
        excess = torch.maximum(energy - radius, product).clamp_min(0.)
        normal = normal + (excess / energy.clamp_min(1.e-300)) * centered
    move = normal[:, 3:] / 3. - normal[:, :3]
    primary = _advance(proposal[:, :3], move)
    d, bass, v = primary.unbind(1)
    return torch.cat((primary, (dry - ((d + bass) + v))[:, None]), 1)


def _search(dry, repaired, eligible, first, b, offsets, radii, mode):
    if mode not in MODES:
        raise ValueError("Unknown recovery method")
    attempt = first
    result = repaired
    accepted = torch.zeros_like(eligible, dtype=torch.int64)
    for index in range(1, ROUNDS + 1):
        pending = eligible & (accepted == 0)
        if not pending.any():
            break
        if mode == PRIMARY:
            attempt = normal_step(dry, attempt, b, offsets, radii)
        else:
            attempt = prior.one_step(dry, attempt, b, offsets, radii, residual=True)
        distance = (attempt.double() - first.double()).abs().flatten(1).amax(1)
        usable = pending & (distance <= CAP) & bounds._certified(attempt, b, offsets, radii).flatten()
        result = torch.where(usable[:, None, None, None], attempt, result)
        accepted = torch.where(usable, index, accepted)
    if not bounds._certified(result, b, offsets, radii).all():
        raise ArithmeticError("Output violates a registered source constraint")
    if ((result != repaired).flatten(1).any(1) & (~eligible | (accepted == 0))).any():
        raise ArithmeticError("Changed an ineligible block")
    return result, accepted


def comparison(dry, released, candidate, *, modes=MODES):
    """Measure the earlier methods once, then independently continue each remaining failure."""
    if not modes or len(set(modes)) != len(modes) or any(k not in MODES for k in modes):
        raise ValueError("Select distinct bounded recovery methods")
    original, repaired, rejected, recovered = prior.comparison(dry, released, candidate)
    eligible = rejected & ~recovered
    estimates = {"inward": original, "repaired": repaired}
    attempts = {}
    if eligible.any():
        terms = _first(dry, released, candidate)
        if (eligible & bounds._certified(*terms).flatten()).any():
            raise ArithmeticError("Original first proposal no longer agrees with the failure record")
        for mode in modes:
            estimates[mode], attempts[mode] = _search(dry, repaired, eligible, *terms, mode)
    else:
        for mode in modes:
            estimates[mode] = repaired
            attempts[mode] = torch.zeros_like(eligible, dtype=torch.int64)
    return estimates, rejected, recovered, attempts


def project(dry, released, candidate, *, mode=PRIMARY):
    estimates, _, _, _ = comparison(dry, released, candidate, modes=(mode,))
    y = estimates[mode]
    return y, (y != released).flatten(1).any(1)


def protect(dry, released, candidate, *, mode=PRIMARY):
    """Use fixed 1,024-sample windows, including the padded final window."""
    def checked(x, baseline, new):
        return project(x, baseline, new, mode=mode)
    return bounds._apply_blocks(dry, released, candidate, bounds.BLOCK, checked)
