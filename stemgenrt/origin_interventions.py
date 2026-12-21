"""Localize a playback discrepancy by replacing complete, aligned estimates.

Each bit selects a native or CUDA render at one start. All eight mixtures
use the published order of operations, including float32 residual Other.
No signal generated during this diagnostic is a proposed deployment blend.
"""
import numpy as np

from . import playback_differences as diff
from . import rate_shift_ensemble as ensemble

ORIGINS = (0, *ensemble.OFFSETS)
REPLACEMENTS = tuple(range(8))
WEIGHTS = (.5, .25, .25)
SIZE = 32768


def blend(mix, aligned):
    """Identical to the offset average after dropping the inserted leading zeros."""
    if len(aligned) != len(ORIGINS):
        raise ValueError("Expected the three aligned estimates")
    original, *shifted = aligned
    result = original[:3].astype(np.float64)
    for candidate in shifted:
        result += .25 * (candidate[:3].astype(np.float64) - original[:3])
    drums, bass, vocals = result.astype(np.float32)
    return np.stack((drums, bass, vocals, mix - ((drums + bass) + vocals)))


def reconstruct(mix, estimates):
    """Validate residuals even though only three instruments enter the average."""
    mix = ensemble.checked_mix(mix)
    if len(estimates) != 3 or ORIGINS != (0, 43, 85):
        raise ValueError("Expected three fixed playback starts")
    for y in estimates:
        ensemble.checked_render(mix, lambda _, value=y: value)
    result = np.empty_like(estimates[0])
    for lo in range(0, mix.shape[-1], SIZE):
        sub = slice(lo, lo + SIZE)
        part = blend(mix[:, sub], [y[..., sub] for y in estimates])
        result[..., sub] = part
    return ensemble.checked_render(mix, lambda _: result)


def identities(histogram):
    """For each swap count common, corrected and newly failing positions."""
    hist = np.asarray(histogram)
    if hist.shape != (128,) or not np.issubdtype(hist.dtype, np.integer) or np.any(hist < 0):
        raise ValueError("Expected counts by failure pattern with an exact all-CUDA control")
    outcomes = []
    for swap in REPLACEMENTS:
        current = np.arange(128) & (1 << swap) != 0
        initial = np.arange(128) & 1 != 0
        outcomes.append(dict(
            mask=swap, cuda_starts=[k for j,k in enumerate(ORIGINS) if swap & (1 << j)],
            outside=int(hist[current].sum()), retained=int(hist[initial & current].sum()),
            corrected=int(hist[initial & ~current].sum()), introduced=int(hist[~initial & current].sum()),
        ))
    return outcomes


def paired(mix, native, cuda):
    """Replay every subset of replacements against one fixed CUDA reference.

    Histogram bit k says whether the scalar failed in experiment k. The
    highest bit must be clear because experiment seven replaces all starts.
    """
    host, target = [reconstruct(mix, values) for values in (native, cuda)]
    comparison = diff.stems(host, target)
    patterns = np.zeros((4,128), dtype=np.int64)
    peaks = np.zeros((4,8), dtype=np.float64)
    terms = np.zeros((4,3), dtype=np.float64)
    rounding = np.zeros(4, dtype=np.float64)
    for lo in range(0, mix.shape[-1], SIZE):
        sub = slice(lo, lo + SIZE)
        actual = host[..., sub].astype(np.float64)
        reference = target[..., sub].astype(np.float64)
        limit = diff.ABSOLUTE + diff.RELATIVE * np.abs(reference)
        residual = actual - reference
        for j,w in enumerate(WEIGHTS):
            contribution = w * (native[j][..., sub].astype(np.float64) - cuda[j][..., sub])
            terms[:,j] = np.maximum(terms[:,j], np.abs(contribution).max(axis=(1,2)))
            residual -= contribution
        rounding = np.maximum(rounding, np.abs(residual).max(axis=(1,2)))
        pattern = np.zeros_like(reference, dtype=np.uint8)
        for swap in REPLACEMENTS:
            selected = [(cuda if swap & (1 << j) else native)[j][..., sub] for j in range(3)]
            replay = blend(mix[:, sub], selected)
            delta = np.abs(replay.astype(np.float64) - reference)
            if not np.isfinite(delta).all():
                raise ArithmeticError("Nonfinite swapped playback")
            peaks[:,swap] = np.maximum(peaks[:,swap], delta.max(axis=(1,2)))
            pattern |= (delta > limit).astype(np.uint8) << swap
        if np.any(pattern >= 128) or np.any(peaks[:,7]):
            raise ArithmeticError("Replacing all three starts failed the exact CUDA control")
        for j, values in enumerate(pattern):
            patterns[j] += np.bincount(values.ravel(), minlength=128)
    by_stem = {}
    for i, name in enumerate(diff.STEMS):
        checks = comparison["stems"][name]
        swaps = identities(patterns[i])
        if (sum(patterns[i]) != mix.size or swaps[0]["outside"] != checks["outside"]
                or peaks[i,0] != checks["peak"] or swaps[7]["outside"]):
            raise ArithmeticError("Inconsistent swap control")
        for v in swaps:
            v["peak"] = float(peaks[i,v["mask"]])
        by_stem[name] = dict(patterns=patterns[i].tolist(), swaps=swaps,
                             contribution_peaks=terms[i].tolist(), reconstruction_remainder_peak=float(rounding[i]))
    return dict(comparison=comparison, replacements=by_stem)
