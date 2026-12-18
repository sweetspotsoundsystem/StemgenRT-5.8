"""Balance music and physical interventions within each parameter group.

The two directions are measured before clipping. Their dot products with the
combined direction are nonnegative in exact arithmetic. AdamW may rotate the
actual displacement. Record both so this distinction can be checked.
"""
import math

import torch

from . import specialist_exchange_objective as natural
from . import stem_assignment as assignment, stem_blends_focus as exposure
from . import stem_blends_objective as blends

SCHEMA = "music-intervention-gradient-balance-v1"
GROUPS = ("head", "workers")
MUSIC = natural.NATURAL_WEIGHT + blends.WEIGHT + assignment.WEIGHT
EDITS = (1. - natural.NATURAL_WEIGHT) + exposure.WEIGHT
RATIO = EDITS / MUSIC
FIELDS = ("music_length", "edit_length", "cosine", "edit_ratio", "original_length",
          "proposed_length", "music_agreement", "edit_agreement", "update_length",
          "update_music", "update_edits", "relative_change")
LOG_WIDTH = len(GROUPS) * len(FIELDS)


def config():
    return dict(method="balance-two-parameter-gradients", groups=list(GROUPS),
                music_weight=MUSIC, edit_weight=EDITS, ratio=RATIO, first_balanced_step=2,
                conflict="increase-to-bisector-at-opposition", keep_original_length=True,
                use_current_batch_only=True, log_fields=list(FIELDS))


def objectives(natural_loss, controls, direct, consistency, exposed, dominant):
    """Regroup the six original losses without changing their coefficients."""
    extra = (1. - blends.CONSISTENCY)*direct + blends.CONSISTENCY*consistency
    music = natural.NATURAL_WEIGHT*natural_loss + blends.WEIGHT*extra + assignment.WEIGHT*dominant
    edits = (1. - natural.NATURAL_WEIGHT)*controls + exposure.WEIGHT*exposed
    return music, edits


def _cosine(left, right, size_left, size_right):
    # A missing contribution has zero alignment by convention.
    denom = size_left * size_right
    return (torch.dot(left, right) / denom.clamp_min(1.e-150)).clamp(-1., 1.)


def _pair(x, y):
    if (x.ndim != 1 or x.shape != y.shape or not x.numel() or x.device != y.device
            or x.requires_grad or y.requires_grad or x.dtype != y.dtype
            or x.dtype not in (torch.float32, torch.float64)):
        raise ValueError("Expected two equal, detached, floating point vectors")
    if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
        raise ArithmeticError("Nonfinite input to gradient comparison")


def direction(music, edits):
    """Combine two derivatives from one group and preserve their joint norm.

    Let u and v be unit vectors, with signed agreement c. For c below zero,
    raise r from RATIO to RATIO - (1-RATIO)*c. The dot product of u+r*v
    with v is then RATIO*(1+c), and its dot product with u is at least 1+c.
    At exact opposition there is no strictly descending common direction.
    """
    _pair(music, edits)
    a, b = music.double(), edits.double()
    na, nb = a.norm(), b.norm()
    fixed = a + b
    length = fixed.norm()
    c = _cosine(a, b, na, nb)
    if not (na > 0. and nb > 0.):
        r = c.new_zeros(())
        answer = fixed
    else:
        r = RATIO + (1.-RATIO)*(-c).clamp_min(0.)
        proposal = a/na + r*(b/nb)
        norm = proposal.norm()
        if not norm > 1.e-12:
            raise ArithmeticError("The two gradients are exactly opposed")
        answer = proposal * (length/norm)
    output = answer.to(dtype=music.dtype)
    actual = output.double()
    observed = actual.norm()
    report = torch.stack((na, nb, c, r, length, observed,
                          _cosine(a, actual, na, observed), _cosine(b, actual, nb, observed)))
    if (not torch.isfinite(report).all() or (report[6:] < -1.e-6).any()
            or (observed-length).abs() > 2.e-6*length + 1.e-30):
        raise ArithmeticError("Invalid proposed direction")
    return output, report


def movement(music, edits, proposed, applied):
    """Compare the true parameter displacement, including moments and decay.

    The sign convention is old minus new to compare a descent step with
    the positive loss derivative. All four vectors belong to one group.
    """
    for item in (edits, proposed, applied):
        _pair(music, item)
    a, b, delta = music.double(), edits.double(), applied.double()
    fixed = a + b
    change = (proposed.double()-fixed).norm() / fixed.norm().clamp_min(1.e-150)
    size = delta.norm()
    return torch.stack((size, _cosine(a, delta, a.norm(), size),
                        _cosine(b, delta, b.norm(), size), change))


def check_log(step, values):
    if (type(step) is not int or step < 1 or len(values) != LOG_WIDTH
            or not all(type(v) in (int, float) and math.isfinite(v) for v in values)):
        raise ValueError("Incomplete gradient log")
    if step == 1:
        if any(values):
            raise ValueError("The first step must reproduce the assignment control")
        return
    for offset in range(0, LOG_WIDTH, len(FIELDS)):
        na, nb, c, r, old, new, u, v, moved, du, dv, difference = values[offset:offset+len(FIELDS)]
        if (min(na, nb, moved, difference) < 0. or min(old, new) <= 0. or difference > 2.00001
                or any(abs(q) > 1. for q in (c, u, v, du, dv)) or min(u, v) < -1.e-6
                or not math.isclose(old, new, rel_tol=2.e-6, abs_tol=1.e-30)):
            raise ArithmeticError("Inconsistent gradient log")
        expected = RATIO + (1.-RATIO)*max(0., -c) if min(na, nb) > 0. else 0.
        if not math.isclose(r, expected, abs_tol=1.e-12, rel_tol=1.e-12):
            raise ArithmeticError("Changed intervention multiplier")
        if (na == 0. and any((c, u, du))) or (nb == 0. and any((c, v, dv))):
            raise ArithmeticError("Missing component has a nonzero direction")
        if abs(old**2 - (na**2 + nb**2 + 2.*na*nb*c)) > 1.e-7*(na+nb)**2 + 1.e-45:
            raise ArithmeticError("Changed original gradient length")
