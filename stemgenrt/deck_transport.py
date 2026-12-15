"""Move the playhead on a file either before or after frozen separation.

The read functions are reference DSP for known file audio. They allocate
temporary tensors. A real-time host should prepare these reads off its
audio thread. All separation and measurements in the experiment use CUDA.
"""
import math

import torch
from torch.nn import functional as F

from . import specialist_exchange_data as data


RATE = 44100
WARM, LENGTH = data.WARM, data.LENGTH
PERIODS = {"beat": 22050, "half_beat": 11025}
SPEEDS = {"slower": 23, "faster": 27}
DENOMINATOR = 25
MOVES = (*SPEEDS, *PERIODS, "reverse")
CROSSFADE = 128
RADIUS = 64
SAMPLES, GUARD = 57344, 256
WINDOWS = {"whole": (0, SAMPLES), "first": (0, 4096), "late": (48384, 4096)}
METHODS = ("release", "joint")
ACTIONS = ("drums", "bass", "vocals", "rhythm", "other")
TILE = 4096


def _weights(numerator, device):
    # The 25 phases repeat exactly. The speed-up needs an antialias filter.
    cutoff = min(1., .97 * DENOMINATOR / numerator)
    rows = []
    for phase in range(DENOMINATOR):
        row = []
        for j in range(-RADIUS, RADIUS+1):
            t = j - phase / DENOMINATOR
            sinc = cutoff if t == 0 else math.sin(math.pi*cutoff*t) / (math.pi*t)
            taper = .5 * (1. + math.cos(math.pi*t/RADIUS)) if abs(t) < RADIUS else 0.
            row.append(sinc * taper)
        total = math.fsum(row)
        rows.append([x/total for x in row])
    if cutoff == 1.:
        rows[0] = [0.]*RADIUS + [1.] + [0.]*RADIUS
    return torch.tensor(rows, device=device, dtype=torch.float64)


def _pitch(x, cue, offset, length, numerator):
    start = cue + offset*numerator//DENOMINATOR
    stop = cue + (offset+length-1)*numerator//DENOMINATOR
    if start < RADIUS or stop+RADIUS >= x.size(-1):
        raise ValueError("The interpolation kernel would cross a file boundary")
    device = x.device
    coeff = _weights(numerator, device)
    taps = torch.arange(-RADIUS, RADIUS+1, device=device)
    blocks = []
    for lo in range(offset, offset+length, TILE):
        t = torch.arange(lo, min(lo+TILE, offset+length), device=device)*numerator
        center = torch.div(t, DENOMINATOR, rounding_mode="floor") + cue
        h = coeff.index_select(0, t.remainder(DENOMINATOR))
        samples = x.index_select(-1, (center[:, None]+taps).flatten())
        blocks.append((samples.unflatten(-1, h.shape).double()*h).sum(-1).to(x.dtype))
    return torch.cat(blocks, dim=-1)


def _loop(x, cue, offset, length, period):
    if cue < period or cue+CROSSFADE > x.size(-1):
        raise ValueError("The file needs a complete loop and a short tail")
    pos = torch.arange(offset, offset+length, device=x.device).remainder(period)
    source = x.index_select(-1, cue-period+pos)
    # Continue the outgoing signal over the first 128 new samples only.
    # The outgoing and incoming weights add to one at every sample.
    index = pos.clamp(max=CROSSFADE-1)
    u = index.double() * (math.pi / (CROSSFADE-1))
    tail = x.index_select(-1, cue+index)
    alpha = (.5*(1.+torch.cos(u))).to(x.dtype)
    alpha = torch.where(index == CROSSFADE-1, 0., alpha)
    return alpha*tail + (1.-alpha)*source


def read_file(x, move, *, cue=WARM, offset=0, length=SAMPLES):
    """Return a playback range in file coordinates, identical for all channels.

    The cue is the next input sample before the gesture. The offset counts
    output samples since the gesture. Both speeds change pitch. The loop
    repeats the material immediately before the cue. Reverse starts with
    the last sample played. Read a longer range or split the same read
    into shorter ranges without restarting the interpolation phase.
    """
    if (not isinstance(x, torch.Tensor) or x.ndim < 1 or x.numel() == 0
            or x.dtype not in (torch.float32, torch.float64)
            or not isinstance(move, str) or move not in MOVES
            or any(type(v) is not int for v in (cue, offset, length))
            or not 0 < cue <= x.size(-1) or length <= 0 or offset < 0
            or offset+length > 2**55):
        raise ValueError("Expected a supported file move and valid sample indices")
    if move in SPEEDS:
        return _pitch(x, cue, offset, length, SPEEDS[move])
    if move in PERIODS:
        return _loop(x, cue, offset, length, PERIODS[move])
    if offset+length > cue:
        raise ValueError("Reverse would pass the beginning of the file")
    return x[..., cue-offset-length:cue-offset].flip(-1)


def _input(dry, moved):
    # The guard is longer than the separator's final one-hop dependency.
    if (dry.shape != (2, LENGTH) or moved.shape != (2, SAMPLES+GUARD)
            or SAMPLES+GUARD+WARM > LENGTH):
        raise ValueError("Incorrect input duration")
    return F.pad(torch.cat((dry[..., :WARM], moved), -1), (0, LENGTH-WARM-SAMPLES-GUARD))


def _complete(dry, named):
    drums, bass, vocals = named.unbind(0)
    return torch.cat((named, (dry-((drums+bass)+vocals)).unsqueeze(0)), 0)


def _totals(truth, audio):
    # Use the physical input for passthrough. For the Other fader the
    # corresponding target is also the residual of the three references.
    e = audio.double() - truth.double()
    d, b, v, o = e.unbind(0)
    moves = torch.stack((d, b, v, d+b, o))
    direct = moves.square().sum((-1, -2))
    names = e[:3].flatten(1)
    gram = names @ names.T
    closure = (d+b+v+o).square().sum()
    scale = audio.double().square().sum() + truth.double().square().sum()
    return {"errors": direct.tolist(), "gram": gram.tolist(),
            "closure": closure.item(), "scale": scale.item()}


def _validate(audio, shape):
    if (not isinstance(audio, torch.Tensor) or audio.device != data.DEVICE
            or audio.shape != shape or audio.dtype != torch.float32
            or audio.requires_grad or not torch.isfinite(audio).all()):
        raise ValueError("Expected detached finite CUDA stereo samples")


def _outputs(raw, dry):
    if tuple(raw) != METHODS:
        raise ValueError("Expected the original and the joint outputs")
    for y in raw.values():
        _validate(y, (4, 2, LENGTH))
        if not torch.equal(y, _complete(dry, y[:3])):
            raise ArithmeticError("Physical residual changed")


@torch.no_grad()
def measure(plan, dry, truth, render):
    """Compare both processing orders with identical audio and identical weights.

    The render callback receives a move name and a stereo CUDA passage.
    Start from a clean state for every call and keep all pre-roll. Return
    a dict of four stereo estimates per method, aligned to the input.
    """
    data.require_cuda(plan)
    _validate(dry, (2, LENGTH))
    _validate(truth, (4, 2, LENGTH))
    original = render("native", dry)
    _outputs(original, dry)
    source = torch.cat((dry[None], truth[:3], *(m[:3] for m in original.values())), 0)
    results = {}
    for move in MOVES:
        data.require_cuda(plan)
        block = read_file(source, move, length=SAMPLES+GUARD)
        physical = _input(dry, block[0])
        after = render(move, physical)
        _outputs(after, physical)
        x = physical[..., WARM:WARM+SAMPLES]
        target = _complete(x, block[1:4, :, :SAMPLES])
        aligned = {}
        for i, key in enumerate(METHODS):
            before = _complete(x, block[4+3*i:7+3*i, :, :SAMPLES])
            later = after[key][..., WARM:WARM+SAMPLES]
            aligned[key] = {"separate_first": before, "move_first": later}
        spans = {}
        for window, (offset, size) in WINDOWS.items():
            s = slice(offset, offset+size)
            totals = {k: {route: _totals(target[..., s], audio[..., s])
                          for route, audio in pair.items()} for k, pair in aligned.items()}
            spans[window] = {"energy": x[..., s].double().square().sum().item(), "totals": totals}
        results[move] = {
            "input": data.digest([physical]),
            "aligned": data.digest([x, target]),
            "estimates": {k: {r: data.digest([y]) for r, y in z.items()} for k, z in aligned.items()},
            "spans": spans,
        }
    data.require_cuda(plan)
    return results
