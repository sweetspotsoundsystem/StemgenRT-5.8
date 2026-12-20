"""Prime the offline separator from the first part of the file itself.

The first and last stereo samples are repeated at reflection boundaries.
There is no time interpolation, polarity change, crossfade or stem input.
"""
import numpy as np

from . import leading_silence as lead
from .rate_shift_ensemble import checked_mix, checked_render

OPENING = lead.SHORT
PATTERNS = {"mirror": "RFR", "loop": "FFF", "reverse": "RRR", "short_reverse": "R"}
CONTROLS = lead.CONTROLS
SYSTEMS = (*CONTROLS, *PATTERNS)
LENGTHS = {k: lead.LENGTHS[k] for k in CONTROLS}
LENGTHS.update({k: OPENING*len(v) for k, v in PATTERNS.items()})


def prepend(wave, mode):
    """Add one of the fixed histories. Only the first 32,768 frames can enter it."""
    if mode not in PATTERNS:
        raise ValueError("Unregistered warm-up")
    x = checked_mix(wave)
    if x.shape[1] < OPENING:
        raise ValueError("Expected a complete opening")
    first = x[:, :OPENING]
    history = {"F": first, "R": first[:, ::-1]}
    return np.ascontiguousarray(np.concatenate([*(history[t] for t in PATTERNS[mode]), x], axis=-1))


def offline(wave, render, *, after_silence=False):
    """Warm up at sample zero or at one explicitly designated silent boundary.

    For a designated silent boundary, require 131,072 exact stereo zeros
    before the reset. Retain ordinary rendering on shorter inputs, nonzero
    lead-ins and incomplete openings. Never scan for or trim musical content.
    """
    if type(after_silence) is not bool:
        raise TypeError("The boundary selection must be explicit")
    x = checked_mix(wave)
    start = lead.PREFIX if after_silence else 0
    if x.shape[-1] < start+OPENING or np.any(x[:, :start]):
        return checked_render(x, render)
    extended = prepend(x[:, start:], "mirror")
    estimate = checked_render(extended, render)
    result = np.zeros((4, *x.shape), np.float32)
    result[..., start:] = estimate[..., LENGTHS["mirror"]:]
    return checked_render(x, lambda _: result)


def trials(recording):
    """Form four historical controls, one primary arm and three cost controls."""
    x = checked_mix(recording)
    if x.shape != (2, lead.WIDTH):
        raise ValueError("Expected the complete historical comparison")
    dry = np.ascontiguousarray(x[:, lead.ORIGIN:])
    waves = dict(recorded=x, silence=np.pad(dry, ((0, 0), (lead.PREFIX, 0))),
                 restart=dry, short=np.pad(dry, ((0, 0), (lead.SHORT, 0))))
    waves.update({k: prepend(dry, k) for k in PATTERNS})
    return waves


def check_inputs(waves):
    """Verify geometry, stereo order, repeated endpoints and an identical continuation."""
    if tuple(waves) != SYSTEMS:
        raise ValueError("Missing history or incorrect render order")
    dry = checked_mix(waves["restart"])
    if dry.shape[-1] != lead.TAIL:
        raise ValueError("Wrong observation length")
    first = dry[:, :OPENING]
    expected = {"F": first.tobytes(), "R": first[:, ::-1].tobytes()}
    suffix = dry.tobytes()
    for key, wave in waves.items():
        n = LENGTHS[key]
        if checked_mix(wave).shape != (2, n+lead.TAIL) or wave[:, n:].tobytes() != suffix:
            raise ValueError("Changed common music")
        if key in ("silence", "short") and wave[:, :n].tobytes() != bytes(n*8):
            raise ValueError("Wrong silent lead-in")
        for i, direction in enumerate(PATTERNS.get(key, "")):
            if wave[:, i*OPENING:(i+1)*OPENING].tobytes() != expected[direction]:
                raise ValueError("Warm-up does not match the opening")


def matched(waves, render_many):
    """Keep the historical four-lane schedule, then reset for the new comparisons."""
    check_inputs(waves)
    outputs = {}
    for group in (CONTROLS, tuple(PATTERNS)):
        inputs = [waves[k] for k in group]
        rendered = render_many(inputs)
        for name, x, y in zip(group, inputs, rendered, strict=True):
            outputs[name] = checked_render(x, lambda _, value=y: value)
    return outputs
