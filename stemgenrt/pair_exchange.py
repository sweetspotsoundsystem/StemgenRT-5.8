"""Bound exchanges between pairs of source estimates on each stereo hop."""
import torch
from .hop_rotation import H, EDGE, MAX_DB, inner, norm, reassemble, safe, taper
from . import adaptive_remix as parent

L = parent.L

EPS = 1.e-24
ROUND = 1.e-4
DAMPING = 1.e-5


def pairs(values):
    """Orient every edge once. Both results have shape [blocks,6,2,H]."""
    d, b, v, o = values.unbind(1)
    return torch.stack((d, d, d, b, b, v), dim=1), torch.stack((b, v, o, v, o, o), dim=1)


def excess(p, dry, rest, u):
    """Maximum increase in energy or distance to the dry hop after exchanging u."""
    return norm(u) + 2. * inner(p, u) + inner(dry, u).abs() + inner(rest, u).abs()


def anchor(p, dry, rest, window):
    """A tapered direction away from all four ball boundaries."""
    weight = window * dry
    power = inner(weight, dry).clamp_min(EPS)
    plane = rest - dry * (inner(weight, rest) / power)
    plane = plane - dry * (inner(weight, plane) / power)
    weighted = window * plane
    energy = inner(weighted, plane).clamp_min(EPS)
    v = p - dry * (inner(weight, p) / power)
    v = v - plane * (inner(weighted, v) / energy)
    v = v - dry * (inner(weight, v) / power)
    candidate = window * (v - plane * (inner(weighted, v) / energy))
    projection = inner(p, candidate) - .5 * (inner(dry, candidate).abs() + inner(rest, candidate).abs())
    size = norm(candidate)
    floor = DAMPING * (norm(p) + norm(dry)) + EPS
    amount = (projection / (size + floor)).clamp(0., 1.)
    return amount * candidate, amount.square() * size


def remove_parallel(dry, demand, window):
    """Preserve both tapered edges while removing the component along the aligned dry hop."""
    weight = window * dry
    return demand - weight * (inner(dry, demand) / inner(dry, weight).clamp_min(EPS))


def constrain(p, dry, rest, demand, window, allow_parallel):
    """Retract unsafe proposals along the segment to an allowed exchange."""
    a, budget = anchor(p, dry, rest, window)
    if not allow_parallel:
        demand = remove_parallel(dry, demand, window)
    q = excess(p, dry, rest, demand).clamp_min(0.)
    span = demand + a
    c = norm(span)
    total = budget + q + c
    denom = total.clamp_min(EPS)
    scale = q / denom
    slack = budget / denom
    disc = ((c - q) / denom).square() + slack * (2. - slack)
    # Underestimate the square root so the retraction moves slightly farther inside.
    root = (torch.sqrt(disc + ROUND ** 2) - ROUND).clamp_min(0.)
    fraction = (2. * scale / (1. + root)).clamp_max(1.)
    fraction = torch.where((total < EPS) & (q > 0.), 1., fraction)
    return demand - fraction * span


def aggregate(delta):
    db, dv, do, bv, bo, vo = delta.unbind(1)
    return torch.stack(((db + dv) + do, (bv + bo) - db, vo - (dv + bv)), dim=1) / 3.


def transfers(base, history, weights, window):
    """Filter four donors with three destinations each, then subtract the return paths."""
    n = base.size(0)
    matrix = parent.matrix_inputs(base, history).reshape(n, -1, 2, 4, L, H)
    both = torch.cat((weights[:, :-1], weights[:, 1:]), dim=3).reshape(n, -1, 2, 6, 4, L)
    filtered = torch.matmul(both.transpose(3, 4), matrix)
    flows = filtered[..., :3, :] * (1. - window) + filtered[..., 3:, :] * window
    d, b, v, o = flows.unbind(3)
    # Donor is the first letter. A diagonal coefficient sends that donor to Other.
    dd, db, dv = d.unbind(3)
    bd, bb, bv = b.unbind(3)
    vd, vb, vv = v.unbind(3)
    od, ob, ov = o.unbind(3)
    mid, side = torch.stack((bd - db, vd - dv, od - dd, vb - bv, ob - bb, ov - vv), dim=3).unbind(2)
    return torch.stack((mid + side, mid - side), dim=3).reshape(-1, 6, 2, H)


def adjusted(dry, old, exchanges, window, allow_parallel):
    y, z = pairs(old)
    demand = 3. * window * exchanges
    delta = constrain(.5 * (y - z), dry, y + z - dry, demand, window, allow_parallel)
    return reassemble(dry, old[:, :3] + aggregate(delta))


def transform(dry, old, exchanges, window, allow_parallel):
    """One local correction to a physical four-source estimate on [B,4,2,H]."""
    if not torch.jit.is_tracing():
        if (old.ndim != 4 or old.size(0) < 1 or old.shape[1:] != (4, 2, H)
                or dry.shape != (old.size(0), 1, 2, H) or exchanges.shape != (old.size(0), 6, 2, H) or window.shape != (H,)
                or type(allow_parallel) is not bool or old.dtype != torch.float32
                or any(x.dtype != old.dtype or x.device != old.device for x in (dry, exchanges, window))):
            raise ValueError("Expected aligned FP32 stereo hops")
    new = adjusted(dry, old, exchanges, window, allow_parallel)
    ok = safe(old, new) & safe(old - dry, new - dry)
    return torch.where(ok, new, old)
