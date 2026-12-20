"""Keep longer offline corrections under additional short Drums and Bass energy limits.

All constraints are functions of the mixture and existing separator outputs. There
is no activity detector, label input or learned parameter. The exact short result
is always available as a feasible fallback.
"""
import numpy as np
import torch
from torch.nn import functional as F

from . import inward_protection as short_rule
from . import reverse_context_fusion as fusion
from . import solo_mute_protection as bounds

SHORT = 1024
LONG = 65536
TAPER = 64
CYCLES = 48


def _tiles(x):
    """(stem, stereo, time) to (stem, local block, stereo, time)."""
    return x.unflatten(-1, (-1, SHORT)).transpose(1, 2)


def _untile(x):
    return x.transpose(1, 2).flatten(-2)


def _energy(x):
    return x.square().sum((-1, -2), keepdim=True)


def _inside(delta, offset):
    """Check both ordinary energies and the factored difference near a boundary."""
    new = offset + delta
    improvement = (delta * (new + offset)).sum((-1, -2))
    return (_energy(new) <= _energy(offset)).all() & (improvement <= 0).all()


def _limits(dry, released, short, proposal):
    y = proposal.double()
    base = released.double()
    difference = y - base
    within = _inside(difference, base) & _inside(difference, base - dry.double())
    ref = _tiles(short[:2].double())
    local = _inside(_tiles(y[:2]) - ref, ref)
    return within, local


def _maximum_step(base, anchor, step, mix):
    """Upper end of the feasible line segment from the short waveform to the proposal."""
    quadratic = _energy(step)
    limit = torch.ones_like(quadratic)
    for centre in (0., mix):
        start, old = anchor - centre, base - centre
        available = ((old - start) * (old + start)).sum((-1, -2), keepdim=True).clamp_min(0)
        linear = (start * step).sum((-1, -2), keepdim=True)
        root = (linear.square() + available * quadratic).sqrt()
        # The two forms describe the same nonnegative root. Select the one
        # that avoids subtracting nearly equal values.
        upper = torch.where(linear >= 0, available / (root + linear).clamp_min(1e-300),
                            (root - linear) / quadratic.clamp_min(1e-300))
        limit = torch.minimum(limit, torch.where(quadratic == 0, 1., upper))
    return limit.amin().clamp(0., 1.)


def _project(delta, offsets, budgets, local_limit):
    """Project in the span of nine fixed stereo waveforms per short interval.

    Projection onto a ball scales a vector about its centre. The mixture
    constraint subtracts the mean correction. Neither operation introduces
    a new direction. A small Gram matrix therefore gives the same squared
    norms throughout the cycles. Always certify reconstructed samples.
    """
    # Four short anchors, the mixture and four tapered corrections.
    dry = offsets[0][:1] - offsets[1][:1]
    basis = _tiles(torch.cat((offsets[0], dry, delta))).transpose(0, 1).flatten(2)
    gram = torch.bmm(basis, basis.transpose(1, 2))
    selectors = torch.eye(9, dtype=gram.dtype, device=gram.device)
    centres = (selectors[:4], selectors[:4] - selectors[4])
    budget = [x.transpose(0, 1) for x in budgets]
    cap = local_limit.squeeze(-1).transpose(0, 1)

    def project(x, centre, limit, global_bound):
        y = x + centre
        energy = (torch.bmm(y, gram) * y).sum(-1, keepdim=True).clamp_min(0.)
        if global_bound:
            energy = energy.sum(0, keepdim=True)
        scale = (limit / energy.clamp_min(1e-300)).clamp(0., 1.).sqrt()
        return x + (scale - 1.) * y

    state = selectors[5:].expand(len(gram), -1, -1)
    carry = torch.zeros_like(state[:, :1])
    global_carry = [torch.zeros_like(state) for _ in centres]
    local_carry = torch.zeros_like(state[:, :2])
    for _ in range(CYCLES):
        x = state + carry
        carry = x.mean(1, keepdim=True)
        state = x - carry
        for j in range(2):
            x = state + global_carry[j]
            state = project(x, centres[j], budget[j], True)
            global_carry[j] = x - state
        x = state[:, :2] + local_carry
        projected = project(x, centres[0][:2], cap, False)
        local_carry = x - projected
        state = torch.cat((torch.where(cap > 0., projected, 0.), state[:, 2:]), dim=1)
    blocks = torch.bmm(state, basis).reshape(len(gram), 4, 2, SHORT)
    return _untile(blocks.transpose(0, 1))


def _candidate(dry, released, long, short, n):
    """Cyclic projections in a region, keeping the two physical endpoints fixed."""
    mix, base, anchor = dry.double(), released.double(), short.double()
    index = torch.arange(mix.shape[-1], device=mix.device, dtype=torch.float64)
    distance = torch.minimum(index, n - 1 - index).clamp_min(0)
    movable = (distance > 0).double()
    taper = (.5 - .5 * (torch.pi * (distance / TAPER).clamp_max(1.)).cos())
    delta = (long.double() - anchor) * taper
    offsets, budgets = [], []
    for centre in (0., mix):
        initial, old = anchor - centre, base - centre
        # The omitted edges are held at the short result. Leave a small
        # fraction of its existing slack for final float32 reconstruction.
        spare = ((old - initial) * (old + initial)).sum((-1, -2), keepdim=True).clamp_min(0.)
        offsets.append(initial * movable)
        budgets.append(_energy(offsets[-1]) + (1. - 2.**-7) * spare)
    local = _tiles(anchor[:2] * movable)
    energy = _energy(local)
    relative = (_energy(_tiles(delta[:2])) / energy.clamp_min(1e-300)).sqrt()
    local_limit = energy * (1. - (relative / 16.).clamp_max(2.**-14))
    delta = _project(delta, offsets, budgets, local_limit)
    # Preserve the two capped sources when closing the remaining discrepancy.
    # A radius of exactly zero fixes the entire source. Sending even a
    # rounding remainder there would force the line search to return zero.
    fixed = ((base == 0).all((-1, -2)) | (base == mix).all((-1, -2)))
    delta = torch.where(fixed[:, None, None], 0., delta)
    d, b, v, o = delta.unbind(0)
    v = v - .5 * ((d + b) + (v + o))
    v = torch.where(fixed[2], 0., torch.where(fixed[3], -(d + b), v))
    step = torch.stack((d, b, v, -((d + b) + v))) * movable
    fraction = (1. - 2.**-10) * _maximum_step(base, anchor, step, mix)
    primary = (anchor[:3] + fraction * step[:3]).float()
    other = dry - ((primary[0] + primary[1]) + primary[2])
    return torch.cat((primary, other.unsqueeze(0)), dim=0)


def _region(dry, released, long, short, n):
    # Validate the fallback locally, even when the caller cached the estimates.
    b, y = _tiles(released.double()), _tiles(short.double())
    mix = _tiles(dry.double().unsqueeze(0))
    if not (_inside(y - b, b) & _inside(y - b, b - mix)):
        raise ArithmeticError("Short fallback failed an original bound")
    if not _limits(dry, released, short, long)[0]:
        raise ArithmeticError("Long input failed an original bound")
    if n < 3 or torch.equal(short, long):
        return short, False
    proposal = _candidate(dry, released, long, short, n)
    valid, local = _limits(dry, released, short, proposal)
    if not (valid & local):
        return short, True
    return proposal, False


@torch.inference_mode()
def protect(dry, released, long, short):
    """Return the mixed-window result and physical counts, including partial tails."""
    if dry.ndim != 2 or dry.shape[0] != 2 or not dry.shape[-1] or dry.dtype != torch.float32:
        raise ValueError("Expected a nonempty stereo float32 waveform")
    if not torch.isfinite(dry).all():
        raise ValueError("Nonfinite mixture")
    for x in (released, long, short):
        if x.shape != (4, *dry.shape) or x.dtype != dry.dtype or x.device != dry.device:
            raise ValueError("Expected four aligned stereo float32 estimates")
        if not torch.isfinite(x).all() or not torch.equal(x[3], dry - ((x[0] + x[1]) + x[2])):
            raise ValueError("Invalid estimate or mixture residual")
    result = torch.empty_like(short)
    regions = blocks = rewrites = fallbacks = 0
    for start in range(0, dry.shape[-1], LONG):
        end = min(dry.shape[-1], start + LONG)
        n = end - start
        def piece(x):
            return F.pad(x[..., start:end], (0, -n % SHORT))
        m, old, full, small = map(piece, (dry, released, long, short))
        y, reverted = _region(m, old, full, small, n)
        if (not torch.equal(y[..., 0], small[..., 0])
                or not torch.equal(y[..., n-1], small[..., n-1])
                or torch.count_nonzero(y[..., n:])):
            raise ArithmeticError("Changed endpoint or nonzero padding")
        if not all(_limits(m, old, small, y)):
            raise ArithmeticError("Returned physical samples failed the final check")
        result[..., start:end] = y[..., :n]
        regions += 1
        blocks += (n + SHORT - 1) // SHORT
        rewrites += int(not torch.equal(y, small))
        fallbacks += int(reverted)
    if not torch.equal(result[3], dry - ((result[0] + result[1]) + result[2])):
        raise ArithmeticError("Reconstruction changed the mixture residual")
    return result, dict(regions=regions, short_blocks=blocks, changed_regions=rewrites,
                        rounded_fallbacks=fallbacks, global_inequalities=8*regions,
                        rhythm_inequalities=2*blocks, violations=0)


def render_fitted(wave, separator, weights):
    """Apply the fixed backward filter with both durations after four separator calls."""
    released, extra = fusion.passes(wave, separator, ("reverse",))
    raw = fusion.blend(wave, released, extra["reverse"], weights)
    dry, base, proposal = (torch.from_numpy(np.asarray(x)) for x in (wave, released, raw))
    long, _ = bounds.protect(dry, base, proposal, block_samples=LONG)
    short, _ = short_rule.protect(dry, base, proposal)
    result, _ = protect(dry, base, long, short)
    return result.numpy()
