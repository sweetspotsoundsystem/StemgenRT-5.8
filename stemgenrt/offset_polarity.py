"""Compare polarity choices at fixed offline sample offsets.

The primary estimate uses the unaltered input at sample zero and the inverted
input at the two shifted starts. Each call uses fresh separator state. Signs
are restored before combining the three physical foreground estimates.
"""
import numpy as np

from .mirrored_phase import _equal, _mix
from .rate_shift_ensemble import OFFSETS, checked_mix, checked_render

PRIMARY = "signed"
ARMS = ("original", "released", "equal", PRIMARY, "opposite", "six", "paired", "negative")
PATTERNS = {"released": (1, 1, 1), PRIMARY: (1, -1, -1),
            "opposite": (-1, 1, 1), "negative": (-1, -1, -1)}
ORIGINS = (0, *OFFSETS)
WEIGHTS = (.5, .25, .25)


def inputs(dry, pattern):
    """Construct physical inputs. Always prepend positive zero samples after inversion."""
    x = checked_mix(dry)
    if pattern not in PATTERNS:
        raise ValueError("Unknown polarity pattern")
    out = []
    for start, sign in zip(ORIGINS, PATTERNS[pattern], strict=True):
        audio = np.ascontiguousarray(x if sign == 1 else -x)
        out.append(np.pad(audio, ((0, 0), (start, 0))) if start else audio)
    return out


def _validate(waves, predictions):
    if len(waves) != 3 or len(predictions) != 3:
        raise ValueError("Expected all three physical predictions")
    return [checked_render(x, lambda _, value=y: value) for x, y in zip(waves, predictions, strict=True)]


def _align(outputs, pattern):
    return [sign * y[:3, :, start:].astype(np.float64)
            for sign, y, start in zip(PATTERNS[pattern], outputs, ORIGINS, strict=True)]


def _blend(y, a, b):
    # Preserve the exact order used in the released ensemble.
    result = y.copy()
    result += .25 * (a - y)
    result += .25 * (b - y)
    return result


def separate(dry, render, *, pattern=PRIMARY):
    """One selected three-pass method. Return Drums, Bass, Vocals and residual Other."""
    waves = inputs(dry, pattern)
    outputs = [checked_render(x, render) for x in waves]
    return _mix(dry, _blend(*_align(outputs, pattern)))


def views(dry, render_many):
    """Share all six predictions across eight comparisons, with no state shared between calls."""
    dry = checked_mix(dry)
    positive = inputs(dry, "released")
    negative = inputs(dry, "negative")
    direct = _validate(positive, render_many(positive))
    inverse = _validate(negative, render_many(negative))
    p, a, b = _align(direct, "released")
    n, c, d = _align(inverse, "negative")
    signed = _blend(p, c, d)
    opposite = _blend(n, a, b)
    return dict(original=direct[0], released=_mix(dry, _blend(p, a, b)),
                equal=_equal(dry, direct[0], .5 * (a + b)),
                signed=_mix(dry, signed), opposite=_mix(dry, opposite),
                six=_mix(dry, .5 * (signed + opposite)), paired=_mix(dry, .5 * (p + n)),
                negative=_mix(dry, _blend(n, c, d)))
