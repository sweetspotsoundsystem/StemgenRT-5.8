"""Combine three sample-aligned native renders using stereo-linked local agreement."""
import numpy as np

from .rate_shift_ensemble import OFFSETS, checked_mix, checked_render

WEIGHT_HOP = 512
HALF_WINDOW = 1024
RELATIVE_FLOOR = .25
ABSOLUTE_FLOOR = 1e-12
EQUAL_FRACTION = .5
MODES = ("original", "offset", "uniform", "adaptive")
BLOCK = 32768


def local_weights(replicas):
    """Estimate error variances from three pair energies per physical stem and knot."""
    frames = replicas[0].shape[-1]
    cells = (frames + WEIGHT_HOP - 1) // WEIGHT_HOP
    energies = np.empty((3, 3, cells), dtype=np.float64)
    for pair, (first, second) in enumerate(((0, 1), (0, 2), (1, 2))):
        for left in range(0, frames, BLOCK):
            right = min(left + BLOCK, frames)
            delta = np.subtract(replicas[first][..., left:right], replicas[second][..., left:right], dtype=np.float64)
            squared = np.square(delta, out=delta)
            missing = -squared.shape[-1] % WEIGHT_HOP
            if missing:
                squared = np.pad(squared, ((0, 0), (0, 0), (0, missing)))
            groups = squared.reshape(3, 2, -1, WEIGHT_HOP)
            first_cell = left // WEIGHT_HOP
            energies[pair, :, first_cell:first_cell + groups.shape[2]] = groups.sum(axis=(1, 3))

    knots = np.arange(cells + 1, dtype=np.int64) * WEIGHT_HOP
    stereo_samples = 2 * (np.minimum(frames, knots + HALF_WINDOW) - np.maximum(0, knots - HALF_WINDOW))
    radius = HALF_WINDOW // WEIGHT_HOP
    padded = np.pad(energies, ((0, 0), (0, 0), (radius, radius)))
    window = np.lib.stride_tricks.sliding_window_view(padded, 2 * radius, axis=-1)
    d01, d02, d12 = window.sum(axis=-1) / stereo_samples
    variances = .5 * np.stack((d01 + d02 - d12, d01 + d12 - d02, d02 + d12 - d01))
    floor = np.maximum(ABSOLUTE_FLOOR, RELATIVE_FLOOR * (d01 + d02 + d12) / 6.)
    precision = 1. / np.maximum(variances, floor[None])
    return EQUAL_FRACTION / 3. + (1. - EQUAL_FRACTION) * precision / precision.sum(axis=0, keepdims=True)


def separated_views(mix, separate, modes=MODES):
    """Run exactly three native passes and return requested mixtures of aligned stems."""
    mix = checked_mix(mix)
    if not modes or len(set(modes)) != len(modes) or not set(modes) <= set(MODES):
        raise ValueError("Choose distinct supported sample-origin outputs")
    base = checked_render(mix, separate)
    replicas = [base[:3]]
    for shift in OFFSETS:
        shifted = np.pad(mix, ((0, 0), (shift, 0)))
        replicas.append(checked_render(shifted, separate)[:3, :, shift:])
    weights = local_weights(replicas) if "adaptive" in modes else None
    result = {mode:base if mode == "original" else np.empty_like(base) for mode in modes}
    frames = mix.shape[-1]
    for left in range(0, frames, BLOCK):
        sl = slice(left, min(left + BLOCK, frames))
        reference = base[:3, :, sl].astype(np.float64)
        first, second = (x[..., sl].astype(np.float64) - reference for x in replicas[1:])
        for mode in modes:
            if mode == "original":
                continue
            if mode == "adaptive":
                pos = np.arange(sl.start, sl.stop)
                knot, remainder = np.divmod(pos, WEIGHT_HOP)
                blend = remainder / WEIGHT_HOP
                lower = np.take(weights[1:], knot, axis=-1)
                upper = np.take(weights[1:], knot + 1, axis=-1)
                w1, w2 = (lower + (upper - lower) * blend)[:, :, None, :]
            else:
                w1 = w2 = .25 if mode == "offset" else 1. / 3.
            y = result[mode][..., sl]
            y[:3] = (reference + w1 * first) + w2 * second
            y[3] = mix[..., sl] - ((y[0] + y[1]) + y[2])
    return result
