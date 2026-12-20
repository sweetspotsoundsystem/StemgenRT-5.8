"""Hold the music fixed while varying the state reached before the first sound.

The only proposed intervention is a fresh start after leading digital
silence. The low-level and reference-component histories are controls.
No music samples are removed from the common part of the recording.
"""
import numpy as np

from .rate_shift_ensemble import checked_mix, checked_render

RATE = 44100
WIDTH = 153600
ORIGIN = 98304
PREFIX = 131072
SHORT = 32768
GAP = 4096
GAIN = .001
SEED = 20261213
TAIL = WIDTH - ORIGIN
# Each interval is relative to the start of the common 55,296 samples.
INTERVALS = {"onset": (0,4096), "middle": (4096,22528), "later": (22528,54272)}
CONTROLS = ("recorded", "silence", "restart", "short")
GENERATED = ("noise_plus", "noise_minus", "backing_plus", "backing_minus")
SYSTEMS = (*CONTROLS, *GENERATED)
LENGTHS = dict(recorded=ORIGIN, silence=PREFIX, restart=0, short=SHORT,
               **{name:PREFIX for name in GENERATED})


def _normalized(history):
    # The level control uses the energy in the history only. A silent
    # reference stays silent. A peak limiter avoids a single-sample impulse.
    if history.shape != (2,ORIGIN) or not np.isfinite(history).all():
        raise ValueError("Invalid stereo history")
    peak = np.max(np.abs(history))
    if not peak:
        return np.zeros((2,ORIGIN),np.float32)
    x = history.astype(np.float64)
    scale = min(GAIN / np.sqrt(np.mean(x*x)), .1 / float(peak))
    return (scale * x).astype(np.float32)


def prefixes(drums, vocals, index):
    """Use only earlier Drums and Vocals for the known backing control."""
    if type(index) is not int or not 0 <= index < 140:
        raise ValueError("Unknown source excerpt")
    for v in (drums,vocals):
        if checked_mix(v).shape != (2,WIDTH):
            raise ValueError("Incomplete source excerpt")
    rng = np.random.default_rng(np.random.SeedSequence([SEED,index]))
    pulse = rng.integers(0,2,size=(2,ORIGIN),dtype=np.int8)
    backing = drums[:,:ORIGIN].astype(np.float64) + vocals[:,:ORIGIN]
    controls = {"noise":_normalized(2.*pulse-1.), "backing":_normalized(backing)}
    result = {}
    for key, history in controls.items():
        for name, sign in (("plus",1),("minus",-1)):
            prefix = np.zeros((2,PREFIX),np.float32)
            prefix[:,PREFIX-GAP-ORIGIN:PREFIX-GAP] = history * sign
            result[f"{key}_{name}"] = prefix
    return result


def trials(wave, histories):
    """Return a matched, exactly aligned set of leading histories and music."""
    if checked_mix(wave).shape != (2,WIDTH) or tuple(histories)!=GENERATED:
        raise ValueError("Unexpected prefix schedule")
    tail = np.ascontiguousarray(wave[:,ORIGIN:])
    result = dict(recorded=wave, silence=np.pad(tail,((0,0),(PREFIX,0))),
                  restart=tail, short=np.pad(tail,((0,0),(SHORT,0))))
    for key, x in histories.items():
        if (checked_mix(x).shape != (2,PREFIX) or np.any(x[:,:PREFIX-GAP-ORIGIN])
                or np.any(x[:,-GAP:]) or float(np.max(np.abs(x)))>.100001):
            raise ValueError("History exceeded the assigned prefix")
        result[key] = np.concatenate((x, tail), axis=-1)
    for name in ("noise","backing"):
        if not np.array_equal(histories[name+"_plus"],-histories[name+"_minus"]):
            raise ValueError("Unmatched signs on quiet history")
    if not np.all(np.abs(histories["noise_plus"][:,PREFIX-GAP-ORIGIN:PREFIX-GAP])==np.float32(GAIN)):
        raise ValueError("Unmatched quiet noise level")
    for name, dry in result.items():
        if dry.shape != (2, LENGTHS[name] + TAIL) or dry[:,-TAIL:].tobytes() != tail.tobytes():
            raise ValueError("The common input must be bit-identical")
    return result


def leading_frames(wave):
    """Count exact zero stereo samples without treating a quiet note as a gap."""
    x = checked_mix(wave)
    nonzero = np.flatnonzero(np.any(x != 0, axis=0))
    return int(nonzero[0]) if nonzero.size else x.shape[-1]


def restart_after_silence(wave, render):
    """Reset once after the first 131,072 exactly silent samples, when present.

    Input beyond this fixed prefix is processed unchanged, including further
    zeros. An incomplete or nonzero prefix keeps the ordinary playback.
    """
    x = checked_mix(wave)
    if x.shape[-1] < PREFIX or np.any(x[:,:PREFIX] != 0):
        return checked_render(x, render)
    result = np.zeros((4,*x.shape),np.float32)
    if x.shape[-1] > PREFIX:
        result[...,PREFIX:] = checked_render(x[:,PREFIX:], render)
    return checked_render(x, lambda _:result)


def checked_tail(wave, key, output):
    if key not in LENGTHS or wave.shape != (2, LENGTHS[key]+TAIL):
        raise ValueError("Unexpected start or total frame count")
    y = checked_render(wave, lambda _:output)
    return y[...,-TAIL:]


def matched(trial, render_many):
    """Return complete outputs. The restart resets at the specified boundary."""
    if tuple(trial) != SYSTEMS:
        raise ValueError("Incomplete playback comparison")
    result = {}
    for batch in (CONTROLS, GENERATED):
        waves = [trial[k] for k in batch]
        values = render_many(waves)
        if len(values) != len(batch):
            raise ValueError("Missing prediction")
        for k, x, y in zip(batch, waves, values, strict=True):
            checked_tail(x,k,y)
            result[k] = y
    return result
