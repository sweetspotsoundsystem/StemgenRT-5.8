"""A whole-waveform, two-pass separator at opposite phases of the 128-sample hop."""
import numpy as np

from . import rate_shift_ensemble as ensemble

LEAD = 64


def views(wave, separate, *, compare_released=True):
    """Return the native and two-pass stems, optionally sharing the released reference."""
    wave = ensemble.checked_mix(wave)
    if compare_released:
        result = ensemble.offline_views(wave,separate,("offset",))
    else:
        result = {"original":ensemble.checked_render(wave,separate)}
    base = result["original"]
    shifted = np.pad(wave,((0,0),(LEAD,0)))
    aligned = ensemble.checked_render(shifted,separate)[:3,:,LEAD:]
    d,b,v = (.5*(base[:3].astype(np.float64)+aligned)).astype(np.float32)
    result["two_pass"] = np.stack((d,b,v,wave-((d+b)+v)))
    return result
