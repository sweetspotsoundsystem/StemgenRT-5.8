"""Reversible phase views for three-pass offline separation.

Reflect an N-frame recording to length 2N. Rotate positive frequencies by
one third of a turn and negative frequencies by the opposite angle. Folding
the second half back in time supplies the complementary view, with precisely
the same length and channel convention. Decode both estimates jointly.

The transform runs over a complete excerpt. It is not a streaming operator.
"""
import numpy as np

from .rate_shift_ensemble import OFFSETS, checked_mix, checked_render

PRIMARY = "mixed"
ARMS = ("original", "released", "equal", "rotated", "weighted", PRIMARY)
TURN = complex(-.5, np.sqrt(.75))


def _turn(audio, sign):
    """Rotate conjugate Fourier pairs. DC and the real Nyquist bin stay fixed."""
    spectrum = np.fft.rfft(audio.astype(np.float64, copy=False), axis=-1)
    spectrum[..., 1:-1] *= TURN if sign == 1 else TURN.conjugate()
    return np.fft.irfft(spectrum, n=audio.shape[-1], axis=-1)


def _finite32(audio):
    with np.errstate(over="ignore", invalid="ignore"):
        array = np.ascontiguousarray(audio, dtype=np.float32)
    if not np.isfinite(array).all():
        raise ArithmeticError("Phase transform exceeded float32 range")
    return array


def encode(mix):
    """Return two float32 stereo views. Their joint squared norm is twice the input norm."""
    x = checked_mix(mix)
    n = x.shape[-1]
    transformed = _turn(np.concatenate((x, x[..., ::-1]), axis=-1), 1)
    return _finite32(transformed[..., :n]), _finite32(transformed[..., n:][..., ::-1])


def decode(first, second):
    """Undo the joint rotation in float64, then average the two aligned halves."""
    x, y = np.asarray(first), np.asarray(second)
    if (x.ndim < 2 or x.shape[-2] != 2 or not x.shape[-1] or y.shape != x.shape
            or x.dtype != np.float32 or y.dtype != np.float32
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("Supply matching finite float32 stereo arrays")
    symmetric = _turn(np.concatenate((x, y[..., ::-1]), axis=-1), -1)
    n = x.shape[-1]
    return .5 * (symmetric[..., :n] + symmetric[..., n:][..., ::-1])


def _shifted(pair):
    return [np.pad(x, ((0, 0), (shift, 0)))
            for x, shift in zip(pair, OFFSETS, strict=True)]


def _crop(estimates):
    return tuple(x[:3, :, s:] for x, s in zip(estimates, OFFSETS, strict=True))


def _mix(dry, first_three):
    drums, bass, vocals = _finite32(first_three)
    with np.errstate(over="ignore", invalid="ignore"):
        other = _finite32(dry - ((drums + bass) + vocals))
    return np.stack((drums, bass, vocals, other))


def _equal(dry, original, pair_mean):
    return _mix(dry, (original[:3].astype(np.float64) + 2. * pair_mean) / 3.)


def _checked(waves, outputs):
    """Check the separator contract before alignment on the original grid."""
    if len(waves) != len(outputs):
        raise ValueError("One complete prediction is required for each waveform")
    return [checked_render(x, lambda _, y=y: y)
            for x, y in zip(waves, outputs, strict=True)]


def render(mix, separate):
    """One direct call and two shifted phase views, all with independent states."""
    dry = checked_mix(mix)
    original = checked_render(dry, separate)
    estimates = [checked_render(x, separate) for x in _shifted(encode(dry))]
    return _equal(dry, original, decode(*_crop(estimates)))


def views(mix, render_many):
    """Measure three-pass alternatives with seven distinct renders in two batches.

    The released and equal variants use identical unrotated separator outputs.
    Rotated uses the two phase views with no change to the sample origin.
    Weighted and mixed share both phase and offset. They differ only in weights.
    """
    dry = checked_mix(mix)
    pair = encode(dry)
    unrotated = [dry, *_shifted((dry, dry))]
    rotated = [*pair, *_shifted(pair)]
    base, a, b = _checked(unrotated, render_many(unrotated))
    p, q, s, t = _checked(rotated, render_many(rotated))
    y = base[:3].astype(np.float64)
    x1, x2 = _crop((a, b))
    # Preserve the published subtraction and addition order exactly.
    released = y.copy()
    for aligned in (x1, x2):
        released += .25 * (aligned.astype(np.float64) - base[:3])
    aligned_mean = .5 * (x1.astype(np.float64) + x2)
    raw_mean = decode(p[:3], q[:3])
    mixed_mean = decode(*_crop((s, t)))
    return dict(original=base, released=_mix(dry, released),
                equal=_equal(dry, base, aligned_mean), rotated=_equal(dry, base, raw_mean),
                weighted=_mix(dry, .5 * (y + mixed_mean)), mixed=_equal(dry, base, mixed_mean))
