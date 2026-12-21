"""Blend a fourth, forward or backward separator pass into the released offline stems."""
from functools import lru_cache
import numpy as np
from . import rate_shift_ensemble as ensemble

ARMS = ("forward", "reverse")
EDGES = (250, 2500)
TAPS = 513
HALF = TAPS // 2
BLOCK = 32768


@lru_cache(maxsize=1)
def kernels():
    t = np.arange(TAPS, dtype=np.float64) - HALF
    window = np.hanning(TAPS)
    taps = []
    for frequency in EDGES:
        ratio = 2 * frequency / 44100
        h = ratio * np.sinc(ratio * t) * window
        taps.append(h / h.sum())
    return np.stack(taps)


def passes(wave, render, arms=ARMS):
    wave = ensemble.checked_mix(wave)
    if not arms or not set(arms) <= set(ARMS) or len(set(arms)) != len(arms):
        raise ValueError("Choose distinct registered fourth-pass directions")
    released = ensemble.offline_views(wave, render, ("offset",))["offset"]
    extra = {}
    for arm in arms:
        if arm == "reverse":
            backwards = ensemble.checked_render(np.ascontiguousarray(wave[:, ::-1]), render)
            extra[arm] = np.ascontiguousarray(backwards[..., ::-1])
        else:
            padded = np.pad(wave, ((0, 0), (64, 0)))
            extra[arm] = ensemble.checked_render(padded, render)[..., 64:]
    return released, extra


def split(delta):
    """Three centred, exactly complementary components with zero-extended ends."""
    n = delta.shape[-1]
    size = 1 << (n + TAPS - 2).bit_length()
    response = np.fft.rfft(kernels(), n=size)
    signal = np.fft.rfft(delta, n=size)
    low = np.fft.irfft(signal * response[0], n=size)[..., HALF:HALF+n]
    midlow = np.fft.irfft(signal * response[1], n=size)[..., HALF:HALF+n]
    return np.stack((low, midlow-low, delta-midlow), axis=-1)


def blend(mix, released, fourth, coefficients):
    weights = np.asarray(coefficients, dtype=np.float64)
    if weights.shape != (3,3) or not np.isfinite(weights).all() or np.any((weights < 0) | (weights > .5)):
        raise ValueError("Expected nine bounded stem and band gains")
    out = np.empty_like(released)
    for at in range(0, mix.shape[1], BLOCK):
        end = min(mix.shape[1], at + BLOCK)
        left, right = max(0, at-HALF), min(mix.shape[1], end+HALF)
        delta = fourth[:3,:,left:right].astype(np.float64) - released[:3,:,left:right]
        bands = split(delta)[:,:,at-left:end-left,:]
        out[:3,:,at:end] = (released[:3,:,at:end].astype(np.float64) + (bands*weights[:,None,None,:]).sum(-1)).astype(np.float32)
    out[3] = mix - ((out[0]+out[1])+out[2])
    return out


def render_fitted(mix, separate, arm, coefficients):
    released, other = passes(mix, separate, (arm,))
    return blend(mix, released, other[arm], coefficients)
