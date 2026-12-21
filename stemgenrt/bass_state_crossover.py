"""Cross individual states in a frozen two-path Bass replay.

This is a diagnostic. Path zero is the original dry input. The second path
subtracts Drums, is never edited and must reproduce its complete suffix.
"""
import base64
import hashlib
import math
import zlib

import numpy as np
import torch

from .banded import BandState
from .cuda_block_replay import identical, same_tuple
from .filtered_bass import EXTRA_NAMES, EXTRA_SHAPES

BLOCK, PRIME, OFFSET = 32768, 128, 43
LEFT, RIGHT = 72 * BLOCK, 74 * BLOCK
END = 75 * BLOCK
LEADS = (0, 2, 8, 16, 32, 64)
ORDER = ("local_first", "global_first", "local_second", "global_second", "spectral_tail")
MASKS = tuple(range(1 << len(ORDER)))
SHAPES = ((1, 2, 3968), (2, 17, 80), (2, 1, 160), (1, 1, 2, 128))
EXTRA = EXTRA_SHAPES
NAMES = tuple("bass_" + k for k in (*BandState._fields, *EXTRA_NAMES))
ABSOLUTE, RELATIVE = 2.e-5, 2.e-4


def boundary(lead):
    if type(lead) is not int or lead not in LEADS:
        raise ValueError("Unknown Bass state boundary")
    start = LEFT - lead * BLOCK
    return start, 1 + start // PRIME


def read_state(path, expected, device):
    """A disabled ONNX readout can carry signed zeros. Check its bytes too."""
    with np.load(path, allow_pickle=False) as bank:
        if tuple(bank.files) != NAMES:
            raise ValueError("Wrong native state names or order")
        fields = tuple(bank.values())
    if (any(a.dtype != np.float32 or a.shape != shape or not np.isfinite(a).all()
            for a, shape in zip(fields, SHAPES + EXTRA, strict=True))
            or any(v.any() for v in fields[4:])
            or hashlib.sha256(b"".join(a.tobytes() for a in fields)).hexdigest() != expected):
        raise ValueError("Invalid native state or an active extra readout")
    return BandState(*(torch.from_numpy(x).to(device) for x in fields[:4]))


def _bands(state):
    """The filtered specialist appends the previous gain and FIR delay line."""
    if type(state) is BandState:
        return state
    if type(state) is tuple and len(state) == len(SHAPES) + len(EXTRA):
        return BandState(*state[:len(SHAPES)])
    raise ValueError("Expected a BandState or the full filtered Bass tuple")


def validate_state(state, batch, device):
    _bands(state)
    if type(batch) is not int or batch not in (1, 2):
        raise ValueError("Expected the one- or two-path Bass specialist state")
    shapes = SHAPES if type(state) is BandState else SHAPES + EXTRA
    for i, (x, dims) in enumerate(zip(state, shapes, strict=True)):
        shape = list(dims)
        shape[int(i in (1, 2))] *= batch
        if (not isinstance(x, torch.Tensor) or x.dtype != torch.float32 or x.device != device
                or tuple(x.shape) != tuple(shape) or x.requires_grad or not torch.isfinite(x).all()):
            raise ValueError("Invalid frozen Bass state")


def paths(state, index):
    if type(index) is not int or index not in (0, 1):
        raise ValueError("Invalid path index")
    state = _bands(state)
    return BandState(state.audio_history[index:index+1], state.local_hidden[:, 17*index:17*(index+1)],
                     state.global_hidden[:, index:index+1], state.spectral_numerator_tail[index:index+1])


def components(path):
    return (path.local_hidden[0], path.global_hidden[0], path.local_hidden[1],
            path.global_hidden[1], path.spectral_numerator_tail)


def clone(state):
    """Own every tensor, including the readout state reused by CUDA graph replay."""
    _bands(state)
    return same_tuple(state, [x.clone() for x in state])


def replace(state, native, mask):
    """One bit per layer and one for the synthesis tail. Do not edit graph buffers."""
    if type(mask) is not int or mask not in MASKS or type(native) is not BandState:
        raise ValueError("Invalid crossover")
    if not isinstance(_bands(state).audio_history, torch.Tensor):
        raise ValueError("Invalid audio history")
    device = state[0].device
    validate_state(state, 2, device)
    validate_state(native, 1, device)
    control = paths(state, 0)
    if not identical(control.audio_history, native.audio_history):
        raise ArithmeticError("Audio histories must match bit for bit")
    edited = clone(state)
    target = components(paths(edited, 0))
    for i, (to, src) in enumerate(zip(target, components(native), strict=True)):
        if mask & (1 << i):
            to.copy_(src)
    if (not identical(state[0], edited[0])
            or not all(identical(x, y) for x, y in zip(state[4:], edited[4:], strict=True))
            or not all(identical(x, y) for x, y in zip(paths(state, 1), paths(edited, 1), strict=True))
            or not all(identical(x, y if mask & (1 << i) else z)
                       for i, (x, y, z) in enumerate(zip(target, components(native), components(control), strict=True)))):
        raise ArithmeticError("Changed the wrong memory or paired path")
    return edited


def state_errors(state, native):
    result = {}
    for key, a, b in zip(ORDER, components(paths(state, 0)), components(native), strict=True):
        delta = (a.double() - b.double()).abs()
        result[key] = dict(elements=a.numel(), unequal=int((a != b).sum()), peak=float(delta.max()),
                           rms=float(delta.square().mean().sqrt()))
    return result


def pack(bits):
    if (not isinstance(bits, np.ndarray) or bits.shape != (2, RIGHT-LEFT)
            or bits.dtype != np.bool_):
        raise ValueError("Invalid stereo exception map")
    return base64.b64encode(zlib.compress(np.packbits(bits).tobytes(), 6)).decode("ascii")


def unpack(encoded):
    raw = base64.b64decode(encoded, validate=True)
    expected = (RIGHT - LEFT) // 4
    reader = zlib.decompressobj()
    data = reader.decompress(raw, expected + 1)
    if len(data) != expected or not reader.eof or reader.unused_data or reader.unconsumed_tail:
        raise ValueError("Incorrect exception map length or trailing bytes")
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8)).astype(bool).reshape(2, RIGHT-LEFT)


def compare(native, control, test):
    """Keep the threshold fixed at the unmodified CUDA value for every swap."""
    if (not isinstance(control, torch.Tensor) or
            any(not isinstance(x, torch.Tensor) or x.device != control.device or x.dtype != torch.float32
                or x.shape != (2, RIGHT - LEFT) or x.requires_grad or not torch.isfinite(x).all()
                for x in (native, control, test))):
        raise ValueError("Expected three finite aligned stereo estimates")
    host, ref, trial = (x.double() for x in (native, control, test))
    threshold = ABSOLUTE + RELATIVE * ref.abs()
    before = (host-ref).abs() > threshold
    err = (host-trial).abs()
    after = err > threshold
    old = int(before.sum())
    stayed, new = int((before & after).sum()), int((~before & after).sum())
    return dict(original=old, retained=stayed, cleared=old-stayed, introduced=new,
                outside=stayed+new, peak=float(err.max()), squared_error=float(err.square().sum()),
                locations=pack(after.cpu().numpy()))


def contributions(counts):
    """Signed reduction in out-of-tolerance values over every insertion order."""
    if (type(counts) not in (list, tuple) or len(counts) != len(MASKS)
            or any(type(x) is not int or not 0 <= x <= 2*(RIGHT-LEFT) for x in counts)):
        raise ValueError("Supply one integer exception count for each mask")
    n = len(ORDER)
    total = math.factorial(n)
    numerators = {}
    for i, label in enumerate(ORDER):
        bit = 1 << i
        numerators[label] = sum((counts[m] - counts[m | bit]) * math.factorial(m.bit_count())
                                * math.factorial(n-1-m.bit_count()) for m in MASKS if not m & bit)
    if sum(numerators.values()) != total * (counts[0] - counts[-1]):
        raise ArithmeticError("Incomplete factorial contrast")
    return dict(orders=total, numerators=numerators)


def sufficient(original, remaining, introduced, studio):
    if (any(type(v) is not int or not 0 <= v <= 2*(RIGHT-LEFT)
            for v in (original, remaining, introduced, studio)) or not original
            or introduced > remaining or remaining-introduced > original
            or original+introduced > 2*(RIGHT-LEFT)):
        raise ValueError("Impossible paired comparison")
    return 100*remaining <= 10*original and 100*introduced <= original and studio == 0
