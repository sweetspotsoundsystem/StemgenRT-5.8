"""Small rotations of the emitted stereo samples that keep the aligned dry hop fixed."""
import math
import torch

H = 128
EDGE = 8
MAX_DB = .035
RATIO = 10. ** (MAX_DB / 10.)
RELATIVE = 1.e-4
ABSOLUTE = 1.e-12


def taper():
    left = [.5 - .5 * math.cos(j * math.pi / EDGE) for j in range(EDGE)]
    return torch.tensor(left + [1.] * (H - 2 * EDGE) + left[::-1], dtype=torch.float32)


def inner(x, y):
    return (x * y).sum((-1, -2), keepdim=True)


def norm(x):
    return inner(x, x)


def contrasts(x):
    d, b, v, o = x.unbind(1)
    return torch.stack((.5 * ((d + b) - (v + o)), (d - b) * math.sqrt(.5),
                        (v - o) * math.sqrt(.5)), dim=1)


def planes(dry, old, displacement, window, chord):
    """Construct all three planes from the same original block."""
    weight = window * dry
    energy = inner(weight, dry)
    valid = energy >= 1.e-24

    def direction(z):
        component = inner(weight, z) / energy.clamp_min(1.e-24)
        return torch.where(valid, window * (z - dry * component), 0.)

    u = direction(contrasts(old))
    v = direction(contrasts(displacement))
    q = norm(u) + RELATIVE * norm(dry) + ABSOLUTE
    a = u / torch.sqrt(q)
    b = (1. if chord else .5) * v / torch.sqrt(q + 4. * norm(v))
    return a, b


def turn(z, a, b, aa, ab, bb):
    """Apply the Cayley transform of b aᵀ − a bᵀ without forming a sample matrix."""
    x, y = inner(z, a), inner(z, b)
    left = (ab - 1.) * y - bb * x
    right = (1. + ab) * x - aa * y
    return z + (a * left + b * right) * (2. / (1. + aa * bb - ab * ab))


def action(original, a, b, chord):
    terms = (a, b, norm(a), inner(a, b), norm(b))
    z = original
    for i in range(3):
        z = turn(z, *(v[:, i:i + 1] for v in terms))
    return original + .5 * (z - original) if chord else z


def safe(x, y):
    """Allow a tiny relative margin for the rounded implementation, protecting exact zeros."""
    e = norm(x)
    equal = (x == y).all(-1, keepdim=True).all(-2, keepdim=True)
    admissible = (e >= 1.e-24) & (norm(y) <= RATIO * e)
    return (admissible | equal).all(1, keepdim=True)


def reassemble(dry, foreground):
    d, b, v = foreground.unbind(1)
    return torch.cat((foreground, dry - ((d + b) + v)[:, None]), dim=1)


def transform(dry, old, proposal, window, chord):
    """Input dry is [N,1,2,128], estimates are [N,4,2,128]. Return complete physical stems."""
    if not torch.jit.is_tracing():
        if (old.ndim != 4 or old.size(0) < 1 or old.shape[1:] != (4, 2, H)
                or dry.shape != (old.size(0), 1, 2, H) or proposal.shape != old.shape or window.shape != (H,)
                or type(chord) is not bool or old.dtype != torch.float32
                or any(x.dtype != old.dtype or x.device != old.device for x in (dry, proposal, window))):
            raise ValueError("Expected aligned FP32 stereo hops")
    a, b = planes(dry, old, proposal - old, window, chord)
    moved = action(old[:, :3], a, b, chord)
    new = reassemble(dry, moved)
    ok = safe(old, new) & safe(old - dry, new - dry)
    return torch.where(ok, new, old)
