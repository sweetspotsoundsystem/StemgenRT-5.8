"""Recover a failed four-stem certificate with foreground or residual rounding steps.

Use the normal of each violated energy constraint, including the effect
of subtracting the three returned sources when forming Other. A step is
usable only when the original eight checks all pass on the rounded result.
"""
import torch
from . import inward_protection as original
bounds = original.bounds


def one_step(dry, proposal, baseline, offsets, radii, *, residual=False):
    """Take one representable step in each coordinate, towards lower excess energy."""
    change = proposal.double() - baseline
    normal = torch.zeros_like(change)
    for off, radius in zip(offsets, radii, strict=True):
        centered = off + change
        increase = (change * (off + centered)).sum((-1,-2), keepdim=True)
        bad = (bounds._energy(centered) > radius) | (increase > 0.)
        normal = normal + torch.where(bad, centered, 0.)
    # Increasing any one foreground sample decreases Other by the same amount.
    direction = normal[:,3:] - normal[:,:3]
    current = proposal[:,:3]
    target = torch.where(direction > 0., float("inf"),
                         torch.where(direction < 0., -float("inf"), current))
    step = torch.nextafter(current, target)
    valid = torch.isfinite(step)
    primary = torch.where(valid, step, current)
    if residual:
        # When the foreground is much quieter than Other, a foreground step
        # can vanish in the final subtraction. Share one step of Other across
        # the three foreground estimates, keeping the original dry sample.
        other = proposal[:,3:]
        aim = torch.where(normal[:,3:] > 0., -float("inf"),
                          torch.where(normal[:,3:] < 0., float("inf"), other))
        adjacent = torch.nextafter(other, aim)
        amount = (other.double() - adjacent.double()) / 3.
        trial = (primary.double() + amount).float()
        primary = torch.where(torch.isfinite(trial), trial, primary)
    d,b,v = primary.unbind(1)
    return torch.cat((primary, (dry - ((d+b)+v))[:,None]), 1)


def comparison(dry, released, candidate):
    """Return the established result, proposal with recovery, and a per-block log."""
    b, offsets, radii, delta, gain = bounds._direction_and_limit(dry, released, candidate)
    mixture = dry[:,None].double()
    mix_energy = bounds._energy(mixture)
    coefficient = (b * mixture).sum((-1,-2), keepdim=True) / mix_energy.clamp_min(1.e-300)
    anchor = coefficient * mixture
    step = gain * delta
    reference_energy = mix_energy + bounds._energy(b).sum(1, keepdim=True)
    size = (bounds._energy(step).sum(1, keepdim=True) / reference_energy.clamp_min(1.e-300)).sqrt()
    retreat = size.clamp(max=original.MAX_RETREAT)
    output = released.clone()
    accepted = torch.zeros_like(gain, dtype=torch.bool)
    initial = None
    for factor in original.MULTIPLIERS:
        weight = factor * retreat
        correction = (1.-weight) * step + weight * (anchor-b)
        proposed = bounds._restore(dry, b, correction, 1.)
        if initial is None:
            initial = proposed
        verified = bounds._certified(proposed, b, offsets, radii)
        output = torch.where(verified & ~accepted, proposed, output)
        accepted = accepted | verified
        if accepted.all():
            break
    # No previously accepted block can change. Try the residual only if needed.
    usable = torch.zeros_like(accepted)
    repaired = output
    if not accepted.all():
        attempt = one_step(dry, initial, b, offsets, radii)
        usable = ~accepted & bounds._certified(attempt, b, offsets, radii)
        repaired = torch.where(usable, attempt, output)
        if not (accepted | usable).all():
            second = one_step(dry, initial, b, offsets, radii, residual=True)
            extra = ~(accepted | usable) & bounds._certified(second, b, offsets, radii)
            repaired = torch.where(extra, second, repaired)
            usable = usable | extra
    if not bounds._certified(repaired, b, offsets, radii).all():
        raise ArithmeticError("A rounded output violated a source bound")
    return output, repaired, (~accepted).flatten(), usable.flatten()


def project(dry, released, candidate):
    _, repaired, _, _ = comparison(dry, released, candidate)
    return repaired, (repaired != released).flatten(1).any(1)


def protect(dry, released, candidate):
    """Use the existing block order, padding and residual convention."""
    return bounds._apply_blocks(dry, released, candidate, bounds.BLOCK, project)
