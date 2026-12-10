"""Offline four-stem averaging over two playback rates or two sub-hop origins."""
from functools import lru_cache

import numpy as np


RATES = ((16, 15), (15, 16))
OFFSETS = (43, 85)


@lru_cache(maxsize=1)
def _filter():
    half = 32 * 16
    lag = np.arange(-half, half + 1)
    taps = np.sinc(lag / 16) * np.kaiser(lag.size, 8.6)
    return taps / taps.sum()


def change_rate(samples, up, down):
    """Resample along the time axis, aligned to sample zero with zero extension."""
    if (up, down) not in RATES:
        raise ValueError("Choose one of the two reciprocal 15:16 rates")
    samples = np.asarray(samples)
    if samples.ndim < 1 or samples.shape[-1] == 0:
        raise ValueError("The resampler needs at least one frame")
    taps = _filter()
    half = (len(taps) - 1) // 2
    reach = (half + up - 1) // up
    padded = np.pad(samples, [(0, 0)] * (samples.ndim - 1) + [(reach, reach)])
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * reach + 1, axis=-1)
    size = (samples.shape[-1] * up + down - 1) // down
    output = np.empty((*samples.shape[:-1], size), np.float32)
    offsets = np.arange(-reach, reach + 1)
    for phase in range(min(up, size)):
        first, fraction = divmod(phase * down, up)
        indices = half + fraction - offsets * up
        weights = np.zeros(indices.size, np.float64)
        inside = (indices >= 0) & (indices < len(taps))
        weights[inside] = up * taps[indices[inside]]
        dest = output[..., phase::up]
        frame = windows[..., first:first + down * dest.shape[-1]:down, :]
        dest[...] = np.einsum("...ij,j->...i", frame, weights, dtype=np.float64)
    return output


def checked_mix(mix):
    mix = np.asarray(mix)
    if mix.dtype != np.float32 or mix.ndim != 2 or mix.shape[0] != 2 or not mix.shape[-1] or not np.isfinite(mix).all():
        raise ValueError("Expected finite stereo float32 audio with at least one frame")
    return mix


def checked_render(wave, separate):
    y = np.asarray(separate(np.ascontiguousarray(wave)))
    if y.shape != (4, *wave.shape) or y.dtype != np.float32 or not np.isfinite(y).all():
        raise ValueError("Separator returned invalid physical stems")
    if not np.array_equal(y[3], wave - ((y[0] + y[1]) + y[2])):
        raise ValueError("Separator returned inconsistent residual Other")
    return y


def offline_views(mix, separate, modes=("rate", "offset")):
    """Compare fixed ensembles using a reset, mixture-only separator on each member.

    Input has shape (2, frames). The callback returns aligned float32 Drums, Bass,
    Vocals and residual Other with shape (4, 2, frames). The two optional ensembles
    share a single run on the original waveform.
    """
    mix = checked_mix(mix)
    if not modes or not set(modes) <= {"rate", "offset"} or len(set(modes)) != len(modes):
        raise ValueError("Choose unique rate or offset ensembles")

    base = checked_render(mix, separate)
    result = {"original": base}
    frames = mix.shape[-1]
    for mode in modes:
        instruments = base[:3].astype(np.float64)
        if mode == "rate":
            for up, down in RATES:
                encoded = change_rate(mix, up, down)
                warped_stems = checked_render(encoded, separate)[:3]
                # Only pull back the separator's change. A round trip of the dry
                # estimates would independently filter their high frequencies.
                difference = warped_stems - change_rate(base[:3], up, down)
                instruments += .25 * change_rate(difference, down, up)[..., :frames].astype(np.float64)
        else:
            for shift in OFFSETS:
                shifted = np.pad(mix, ((0, 0), (shift, 0)))
                aligned = checked_render(shifted, separate)[:3, :, shift:]
                instruments += .25 * (aligned.astype(np.float64) - base[:3])
        drums, bass, vocals = instruments.astype(np.float32)
        result[mode] = np.stack((drums, bass, vocals, mix - ((drums + bass) + vocals)))
    return result
