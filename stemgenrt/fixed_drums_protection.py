"""Experimental offline protection that keeps the released Drums waveform fixed.

The backward pass and its fitted band gains are unchanged. Only Bass and
Vocals can move independently. Other is always obtained by subtraction.
"""
import numpy as np
import torch

from . import inward_protection as current
from . import reverse_context_fusion as fusion
from . import solo_mute_protection as bounds

SUM_FRACTIONS = (1 / 16, 1 / 8, 1 / 4)


def _dot(a, b):
    return (a * b).sum((-2, -1), keepdim=True)


def _projection(a, axis):
    return _dot(a, axis) / _dot(axis, axis).clamp_min(1e-300) * axis


def _signal(dry, drums, bass, vocals):
    return torch.stack((drums, bass, vocals, dry - ((drums + bass) + vocals)), 1)


def _anchor(movable, mixture):
    # Project onto a space containing both the input and the sum of the
    # movable sources. Dropping any perpendicular component cannot increase
    # the two squared distances to zero and the input. Unlike projection on
    # the input alone, this also preserves the movable sum in exact arithmetic.
    bank = movable.sum(1, keepdim=True)
    orthogonal = bank - _projection(bank, mixture)
    first = _projection(movable, mixture)
    extra = _projection(movable - first, orthogonal)
    usable = _dot(orthogonal, orthogonal) > 1e-22 * (_dot(bank, bank) + _dot(mixture, mixture))
    return first + torch.where(usable, extra, 0.)


def _adjacent(a, direction):
    target = torch.where(direction > 0, torch.inf, torch.where(direction < 0, -torch.inf, a))
    result = torch.nextafter(a, target)
    return torch.where(torch.isfinite(result), result, a)


def _normal(proposal, baseline, offsets, radii):
    delta = proposal.double() - baseline
    normal = torch.zeros_like(baseline)
    for center, radius in zip(offsets, radii, strict=True):
        shifted = center + delta
        failed = (bounds._energy(shifted) > radius) | (_dot(delta, center + shifted) > 0.)
        normal += torch.where(failed, shifted, 0.)
    return normal


def _rounding_step(dry, proposal, normal, share):
    pair = _adjacent(proposal[:, 1:3], normal[:, 3:] - normal[:, 1:3])
    if share:
        other = proposal[:, 3:]
        nearby = _adjacent(other, -normal[:, 3:])
        attempt = (pair.double() + .5 * (other.double() - nearby.double())).float()
        pair = torch.where(torch.isfinite(attempt), attempt, pair)
    return _signal(dry, proposal[:, 0], pair[:, 0], pair[:, 1])


def _adjust_sum(dry, proposal, direction, fraction):
    drums, bass, vocals, _ = proposal.unbind(1)
    prefix = drums + bass
    total = prefix + vocals
    adjacent = _adjacent(total, direction)
    step = (adjacent.double() - total.double()) * fraction
    toward = (vocals.double() + step).float()
    back = (vocals.double() - step).float()
    # Use the forward change only if it achieves the desired rounded sum.
    # A reverse change can restore Vocal headroom where that sum stays fixed.
    forward_ok = ((prefix + toward) == adjacent) & (adjacent != total) & torch.isfinite(toward)
    reverse_ok = ((prefix + back) == total) & torch.isfinite(back)
    value = torch.where(forward_ok, toward, torch.where(reverse_ok, back, vocals))
    return _signal(dry, drums, bass, value)


def _limits(dry, released):
    baseline = released.double()
    offsets = (baseline, baseline - dry[:, None].double())
    return baseline, offsets, tuple(bounds._energy(x) for x in offsets)


def _trial(dry, released, raw):
    candidate = _signal(dry, released[:, 0], raw[:, 1], raw[:, 2])
    movable, _, _, delta, gain = bounds._direction_and_limit(dry, released[:, 1:], candidate[:, 1:])
    x = dry[:, None].double()
    anchor = _anchor(movable, x)
    step = gain * delta
    energy = bounds._energy(x) + bounds._energy(released.double()).sum(1, keepdim=True)
    amount = (bounds._energy(step).sum(1, keepdim=True) / energy.clamp_min(1e-300)).sqrt()
    margin = amount.clamp(max=current.MAX_RETREAT)
    limits = _limits(dry, released)
    accepted = torch.zeros_like(margin, dtype=torch.bool)
    output = released
    for count, factor in enumerate(current.MULTIPLIERS):
        a = factor * margin
        correction = (1. - a) * step + a * (anchor - movable)
        pair = (movable + correction)[:, :2].float()
        proposal = _signal(dry, released[:, 0], pair[:, 0], pair[:, 1])
        if count == 0:
            initial = proposal
        good = bounds._certified(proposal, *limits)
        output = torch.where(good & ~accepted, proposal, output)
        accepted = accepted | good
        if accepted.all():
            break
    return output, initial, accepted, limits


def comparison(dry, released, raw):
    """Return the unmodified trial, repaired trial, fallback and recovery masks."""
    previous, proposal, accepted, limits = _trial(dry, released, raw)
    fallback = ~accepted
    output = previous
    if not accepted.all():
        normal = _normal(proposal, *limits)
        for share in (False, True):
            attempt = _rounding_step(dry, proposal, normal, share)
            good = ~accepted & bounds._certified(attempt, *limits)
            output = torch.where(good, attempt, output)
            accepted = accepted | good
        if not accepted.all():
            other = proposal[:, 3].double()
            old = released[:, 3].double()
            direction = torch.zeros_like(old)
            for center in (0., dry.double()):
                a, b = other - center, old - center
                failed = (bounds._energy(a) > bounds._energy(b)) | (_dot(a - b, a + b) > 0.)
                direction += torch.where(failed, a, 0.)
            for fraction in SUM_FRACTIONS:
                attempt = _adjust_sum(dry, proposal, direction, fraction)
                good = ~accepted & bounds._certified(attempt, *limits)
                output = torch.where(good, attempt, output)
                accepted = accepted | good
    if not bounds._certified(output, *limits).all():
        raise ArithmeticError("Fixed-Drums proposal violated a source constraint")
    return previous, output, fallback.flatten(), (fallback & accepted).flatten()


def _project(dry, released, raw):
    output = comparison(dry, released, raw)[1]
    return output, (output != released).flatten(1).any(1)


def _no_repair(dry, released, raw):
    output = _trial(dry, released, raw)[0]
    return output, (output != released).flatten(1).any(1)


def _after(dry, released, protected):
    proposed = _signal(dry, released[:, 0], protected[:, 1], protected[:, 2])
    valid = bounds._certified(proposed, *_limits(dry, released))
    result = torch.where(valid, proposed, released)
    return result, (result != released).flatten(1).any(1)


def protect(dry, released, candidate, *, mode="fixed"):
    """Protect stereo float32 stems on 1,024-sample blocks.

    Pass the raw fourth pass for fixed and unrepaired modes.
    For the after control, pass the already protected four-stem result.
    """
    operators = {"fixed": _project, "unrepaired": _no_repair, "after": _after}
    if mode not in operators:
        raise ValueError("Use fixed, unrepaired or after")
    y, info = bounds._apply_blocks(dry, released, candidate, bounds.BLOCK, operators[mode])
    if not torch.equal(y[0].contiguous().view(torch.int32), released[0].contiguous().view(torch.int32)):
        raise ArithmeticError("Drums changed")
    if not torch.equal(y[3], dry - ((y[0] + y[1]) + y[2])):
        raise ArithmeticError("Other was not reconstructed")
    return y, info


def render_fitted(wave, separator, weights):
    """Apply the original backward band gains and the optional fixed-Drums guard."""
    released, extra = fusion.passes(wave, separator, ("reverse",))
    raw = fusion.blend(wave, released, extra["reverse"], weights)
    return protect(torch.from_numpy(np.asarray(wave)), torch.from_numpy(released), torch.from_numpy(raw))[0].numpy()
