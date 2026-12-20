"""Dry-only placement and shared stereo time changes on synthetic signals."""
import math

import numpy as np
import pytest
import torch

from stemgenrt import deck_tempo as t


STEP = 1024
R = 384
RATES = ("tempo_down", "tempo_up")


def tone(k, frames):
    x = torch.arange(k, dtype=torch.double) * (2. * math.pi / k)
    return torch.stack((x.sin(), .7 * x.cos())).float().repeat(1, (frames+k-1)//k)[:, :frames]


@pytest.fixture(scope="module", params=RATES)
def passage(request):
    g = torch.Generator().manual_seed(861)
    dry = torch.randn(2, STEP*15, generator=g) * .05
    return dry, t.place(dry, request.param, cue=101, length=STEP*9+318)


def nominal(p, i):
    n = 23 if p.rate == RATES[0] else 27
    return p.cue + round(i*STEP*n/25)


def test_starts_match_independent_numpy(passage):
    dry, p = passage
    dry = dry.numpy().astype(np.float64)
    starts = [p.cue]
    for i in range(1, len(p.starts)):
        prev = starts[-1] + STEP
        y = dry[:, prev:prev+STEP]
        power = np.sum(y*y)
        best, score = 0, -np.inf
        for shift in range(-R, R+1):
            j = nominal(p, i) + shift
            x = dry[:, j:j+STEP]
            value = np.sum(x*y) / math.sqrt(np.sum(x*x)*power) - .01*(shift/R)**2
            if value > score:
                best, score = j, value
        starts.append(best)
    assert p.starts.tolist() == starts


@pytest.mark.parametrize("scale", (-4., 1., .125))
def test_polarity_channel_order_and_scale(passage, scale):
    dry, p = passage
    changed = t.place(scale*dry.flip(0), p.rate, cue=p.cue, length=p.length)
    assert torch.equal(changed.starts, p.starts)


@pytest.mark.parametrize("cut", (1, 127, 128, 1023, 1024, 1025, 3017, 9216))
def test_chunk_boundaries(passage, cut):
    dry, p = passage
    full = t.read(dry, p)
    assert torch.equal(full[:, :STEP], dry[:, p.cue:p.cue+STEP])
    before, after = t.read(dry, p, length=cut), t.read(dry, p, offset=cut)
    assert torch.equal(torch.cat((before, after), -1), full)


@pytest.mark.parametrize("channel", (0, 1))
def test_direct_splices(passage, channel):
    dry, p = passage
    v = dry[channel].numpy().astype(np.float64)
    starts = p.starts.tolist()
    samples = [v[starts[0]:starts[0]+STEP]]
    fade = np.sin(.5 * np.pi * np.arange(STEP)/(STEP-1))**2
    for i in range(1, len(starts)):
        a, b = starts[i-1]+STEP, starts[i]
        samples.append((1.-fade)*v[a:a+STEP] + fade*v[b:b+STEP])
    expected = np.concatenate(samples)[:p.length]
    actual = t.read(dry[channel], p).numpy()
    np.testing.assert_allclose(actual, expected, rtol=0., atol=2.e-8)


def test_unchanged_across_different_stem_splits(passage):
    dry, p = passage
    parts = torch.stack((dry.flip(1), dry*.25, -dry.flip(0)))
    all_stems = t.deck._complete(dry, parts)
    out = t.read(all_stems, p)
    mixed = t.read(dry, p)
    torch.testing.assert_close(out.sum(0), mixed, rtol=0., atol=1.e-7)
    for i in range(4):
        assert torch.equal(out[i], t.read(all_stems[i], p))


@pytest.mark.parametrize("period", (32, 50, 64, 71, 80))
@pytest.mark.parametrize("rate", RATES)
def test_periodic_tone_keeps_sample_period(rate, period):
    x = tone(period, 11*STEP)
    p = t.place(x, rate, cue=34, length=7*STEP)
    # Each splice must match the phase at its output time. The origin
    # advances by STEP samples even when STEP is not a whole period.
    clock = p.cue + torch.arange(len(p.starts)) * STEP
    assert torch.all((p.starts - clock).remainder(period) == 0)
    for i, start in enumerate(p.starts.tolist()):
        assert 2 * abs(start - nominal(p, i)) <= period
    assert torch.equal(t.read(x, p), x[:, 34:34+p.length])
    assert abs(p.starts[-1] - nominal(p, 6)) <= R


@pytest.mark.parametrize("value", (0., .5, -1.e-22))
@pytest.mark.parametrize("rate", RATES)
def test_silence_and_constant_follow_nominal_grid(rate, value):
    x = torch.full((2, 8 * STEP), value)
    p = t.place(x, rate, cue=0, length=4*STEP + 1)
    assert p.starts.tolist() == [nominal(p, i) for i in range(5)]
    assert torch.equal(t.read(x, p), x[:, :p.length])


@pytest.mark.parametrize("rate", RATES)
def test_complete_registered_geometry_and_latency(rate):
    dry = torch.zeros((2, t.deck.LENGTH))
    p = t.place(dry, rate, length=t.deck.SAMPLES+t.deck.GUARD)
    assert len(p.starts) == 57 and p.cue == 88064
    assert p.starts[-1] == nominal(p, 56)
    assert t.read(dry, p).shape == (2, 57600)
    assert p.starts[-1] + 2*STEP + R <= dry.shape[-1]
    assert torch.min(p.starts.diff()) > 2*R


@pytest.mark.parametrize("field, value", (
    ("cue", True), ("cue", -1), ("cue", 1.5), ("cue", 90000), ("length", 0),
    ("length", -1), ("length", False), ("length", 999999), ("rate", "slower"),
    ("rate", "tempo"), ("rate", None), ("rate", {}), ("length", 2.5),
))
def test_invalid_geometry(field, value):
    params = {"cue": 0, "length": 10, "rate": "tempo_up"}
    params[field] = value
    with pytest.raises(ValueError):
        t.place(torch.zeros(2, 3*STEP), **params)


@pytest.mark.parametrize("change", (
    lambda z: z[0], lambda z: z[..., None], lambda z: z.expand(2, 2, -1),
    lambda z: z[:, :0], lambda z: z.half(), lambda z: z.double(), lambda z: z.long(),
    lambda z: z.requires_grad_(), lambda z: z.fill_(float("inf")), lambda z: z.fill_(float("nan")),
    lambda z: z[:, :2*STEP-1], lambda z: None,
))
def test_invalid_dry(change):
    with pytest.raises(ValueError):
        t.place(change(torch.zeros(2, 3*STEP)), RATES[0], cue=0, length=1)


@pytest.mark.parametrize("change", (
    lambda p: None, lambda p: p._replace(frames=p.frames+1), lambda p: p._replace(length=-1),
    lambda p: p._replace(starts=None), lambda p: p._replace(starts=p.starts[:, None]),
    lambda p: p._replace(starts=p.starts.float()), lambda p: p._replace(starts=p.starts[1:]),
    lambda p: p._replace(starts=p.starts.clone().index_fill_(0, torch.tensor([0]), 0)),
    lambda p: p._replace(starts=p.starts.clone().index_fill_(0, torch.tensor([1]), -(2**63))),
    lambda p: p._replace(starts=p.starts.clone().index_fill_(0, torch.tensor([-1]), 2**63-1)),
))
def test_invalid_map(passage, change):
    dry, p = passage
    with pytest.raises(ValueError):
        t.read(dry, change(p))


@pytest.mark.parametrize("args", (
    {"offset": True}, {"offset": -1}, {"offset": 1.5}, {"offset": 99999}, {"length": False},
    {"length": -1}, {"length": 0}, {"length": 15.5}, {"length": 10**12}, {"offset": 9200, "length": 400},
))
def test_invalid_request(passage, args):
    dry, p = passage
    with pytest.raises(ValueError):
        t.read(dry, p, **args)


def test_move_order():
    assert t.MOVES == ("slower", "faster", "beat", "half_beat", "reverse", *RATES)
