"""Change tempo by overlapping unresampled grains chosen from the dry file.

Use one splice sequence for the dry signal and every channel of every
stem. The reference implementation allocates and searches on a worker.
It is unsuitable for a real-time audio callback.
"""
import math
from typing import NamedTuple

import torch

from . import deck_transport as deck


STEP = 1024
SEARCH = 384
PENALTY = .01
RATES = {"tempo_down": 23, "tempo_up": 27}
MOVES = (*deck.MOVES, *RATES)


class Placement(NamedTuple):
    starts: torch.Tensor
    cue: int
    length: int
    rate: str
    frames: int


def _grid(rate, cue, length, frames):
    if (not isinstance(rate, str) or rate not in RATES or
            any(type(x) is not int for x in (cue, length, frames)) or
            cue < 0 or length < 1 or frames <= cue or length > 2 * frames):
        raise ValueError("Invalid tempo range")
    count = (length + STEP - 1) // STEP
    # The nearest integer, with no ties for a denominator of 25.
    def position(i):
        return cue + (i * STEP * RATES[rate] + deck.DENOMINATOR // 2) // deck.DENOMINATOR
    if position(count - 1) + (SEARCH if count > 1 else 0) + 2 * STEP > frames:
        raise ValueError("Need a complete final grain and search radius")
    return tuple(position(i) for i in range(count))


def _audio(x):
    return (isinstance(x, torch.Tensor) and x.layout == torch.strided and x.dtype == torch.float32
            and x.numel() > 0 and not x.requires_grad and bool(torch.isfinite(x).all()))


@torch.no_grad()
def place(dry, rate, *, cue=deck.WARM, length=deck.SAMPLES):
    """Choose offsets using only the physical stereo signal in file order."""
    if not _audio(dry) or dry.ndim != 2 or dry.size(0) != 2:
        raise ValueError("Expected a finite float32 stereo file")
    grid = _grid(rate, cue, length, dry.size(-1))
    stereo = dry.double()
    tap = torch.arange(STEP, device=dry.device)
    shifts = torch.arange(-SEARCH, SEARCH + 1, device=dry.device)
    cost = PENALTY * (shifts.double() / SEARCH).square()
    loc = [torch.tensor(cue, device=dry.device, dtype=torch.long)]
    for center in grid[1:]:
        ref = stereo.index_select(1, loc[-1] + STEP + tap)
        trials = stereo[:, center-SEARCH:center+SEARCH+STEP].unfold(1, STEP, 1)
        dot = (trials * ref[:, None]).sum((0, 2))
        power = trials.square().sum((0, 2)) * ref.square().sum()
        similarity = dot / power.sqrt().clamp_min(1.e-30)
        loc.append((center - SEARCH) + (similarity - cost).argmax())
    return Placement(torch.stack(loc), cue, length, rate, dry.size(-1))


def _check(p, source):
    if not isinstance(p, Placement) or not _audio(source) or source.ndim < 1:
        raise ValueError("Expected an audio tensor and a placement")
    grid = _grid(p.rate, p.cue, p.length, p.frames)
    starts = p.starts
    if (source.size(-1) != p.frames or not isinstance(starts, torch.Tensor)
            or starts.layout != torch.strided or starts.dtype != torch.long
            or starts.device != source.device or starts.shape != (len(grid),)):
        raise ValueError("Inconsistent tempo geometry")
    expected = torch.tensor(grid, dtype=torch.long, device=source.device)
    # Inequalities avoid wraparound even on a corrupted int64 position.
    in_range = (starts >= expected - SEARCH) & (starts <= expected + SEARCH)
    if not bool(in_range.all() & (starts[0] == p.cue)):
        raise ValueError("Splice positions outside the search range")


@torch.no_grad()
def read(source, placement, *, offset=0, length=None):
    """Apply a previously selected timeline to any number of aligned channels."""
    _check(placement, source)
    if type(offset) is not int or not 0 <= offset < placement.length:
        raise ValueError("Invalid output offset")
    if length is None:
        length = placement.length - offset
    if type(length) is not int or length < 1 or offset + length > placement.length:
        raise ValueError("Read past the selected range")
    t = torch.arange(offset, offset + length, device=source.device)
    block = torch.div(t, STEP, rounding_mode="floor")
    j = t.remainder(STEP)
    onset = placement.starts.index_select(0, block)
    prior = placement.starts.index_select(0, (block - 1).clamp_min(0)) + STEP
    left = torch.where(block == 0, onset, prior) + j
    first = source.index_select(-1, left)
    second = source.index_select(-1, onset + j)
    fade = .5 - .5 * torch.cos(j.double() * (math.pi / (STEP - 1)))
    fade = torch.where(j == STEP - 1, 1., fade)
    return ((1. - fade) * first.double() + fade * second.double()).float()


@torch.no_grad()
def measure(plan, dry, truth, render):
    """Run the file study with both pitch-changing and overlap-add playback.

    The separator callback has the same contract as deck_transport.measure.
    The native pass is shared across all seven playback moves.
    """
    deck.data.require_cuda(plan)
    original = {}

    def capture(move, audio):
        raw = render(move, audio)
        if move == "native":
            original.update(raw)
        return raw

    results = deck.measure(plan, dry, truth, capture)
    combined = torch.cat((dry[None], truth[:3], *(original[k][:3] for k in deck.METHODS)), 0)
    for rate in RATES:
        deck.data.require_cuda(plan)
        timing = place(dry, rate, length=deck.SAMPLES + deck.GUARD)
        block = read(combined, timing)
        physical = deck._input(dry, block[0])
        output = render(rate, physical)
        deck._outputs(output, physical)
        x = physical[..., deck.WARM:deck.WARM+deck.SAMPLES]
        truth_moved = deck._complete(x, block[1:4, :, :deck.SAMPLES])
        aligned = {}
        for i, method in enumerate(deck.METHODS):
            moved = deck._complete(x, block[4+3*i:7+3*i, :, :deck.SAMPLES])
            played = output[method][..., deck.WARM:deck.WARM+deck.SAMPLES]
            aligned[method] = {"separate_first": moved, "move_first": played}
        spans = {}
        for name, (begin, size) in deck.WINDOWS.items():
            s = slice(begin, begin + size)
            totals = {k: {route: deck._totals(truth_moved[..., s], y[..., s])
                          for route, y in pair.items()} for k, pair in aligned.items()}
            spans[name] = {"energy": x[..., s].double().square().sum().item(), "totals": totals}
        results[rate] = {
            "input": deck.data.digest([physical]),
            "aligned": deck.data.digest([x, truth_moved]),
            "estimates": {k: {r: deck.data.digest([y]) for r, y in z.items()} for k, z in aligned.items()},
            "spans": spans,
        }
    deck.data.require_cuda(plan)
    return results
