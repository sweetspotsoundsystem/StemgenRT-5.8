"""Synthetic controls for changes of file transport. No model or data files."""
import itertools
import math

import pytest
import torch

from stemgenrt import deck_transport as tr


def signal(dtype=torch.float64):
    t = torch.arange(tr.LENGTH, dtype=dtype)
    return torch.stack((torch.sin(t*.041), .31*torch.cos(t*.171)))


def sample(seq, n, speed):
    # Time in the source is counted from the unmodified end of pre-roll.
    point, phase = divmod(speed*n, 25)
    weights = []
    values = []
    for index in range(-64, 65):
        t = index-phase/25
        if abs(t) >= 64:
            continue
        fc = 1. if speed < 25 else .97*25/speed
        z = math.pi*t
        scale = math.cos(math.pi*t/128)**2
        weights.append(scale * (math.sin(z*fc)/z if z else fc))
        values.append(float(seq[tr.WARM+point+index]))
    return math.fsum(w*v for w, v in zip(weights, values, strict=True)) / math.fsum(weights)


@pytest.mark.parametrize("move", tr.MOVES)
@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
def test_fragmented_read_at_every_boundary(move, dtype):
    x = signal(dtype)
    x[0] -= .23*x[1]
    y = x.clone()
    offsets = [0, 1, 27, 126, 128, 4095, 4097, 11011, 11025, 22050, 22118, 44100, 55301, tr.SAMPLES]
    wanted = tr.read_file(x, move)
    reads = [tr.read_file(x, move, offset=a, length=b-a) for a, b in itertools.pairwise(offsets)]
    assert wanted.shape == (2, 57344) and wanted.dtype == dtype
    assert torch.equal(y, x)
    torch.testing.assert_close(torch.cat(reads, -1), wanted, rtol=0., atol=2.e-14 if dtype == torch.float64 else 2.e-7)
    for k, l in ((0, 128), (32768, 1024), (tr.SAMPLES, tr.GUARD)):
        out = tr.read_file(x[None, :, :], move, offset=k, length=l)
        assert out.size() == (1, 2, l)
        if k == tr.SAMPLES:
            torch.testing.assert_close(out[0], tr.read_file(x, move, length=k+l)[..., k:])


@pytest.mark.parametrize("move", tr.MOVES)
def test_same_operation_on_every_source(move):
    x = signal()
    s = torch.stack((x*.25, x.flip(0)*.6, -x*.15))
    y = tr._complete(x, s)
    out = tr.read_file(y, move)
    dry = tr.read_file(x, move)
    torch.testing.assert_close(out.sum(0), dry, rtol=0., atol=1.e-14)
    torch.testing.assert_close(out[0], .25*dry, rtol=0., atol=1.e-15)
    torch.testing.assert_close(out[1], .6*dry.flip(0), rtol=0., atol=1.e-14)
    assert tr.read_file(torch.zeros(tr.LENGTH), move).count_nonzero() == 0


@pytest.mark.parametrize("move", tr.MOVES)
@pytest.mark.parametrize("dc", (-1.6, .07))
def test_dc(move, dc):
    pred = tr.read_file(torch.full((tr.LENGTH,), dc, dtype=torch.float64), move)
    torch.testing.assert_close(pred, torch.full_like(pred, dc), atol=2.e-15, rtol=0.)


@pytest.mark.parametrize("move,numerator", [("slower", 23), ("faster", 27)])
@pytest.mark.parametrize("offset", (0, 1, 102, 2049, 4111, 11024, 22037, 44301, 57319))
def test_pitch_fraction_and_fir(move, numerator, offset):
    x = signal()[1]
    got = tr.read_file(x, move, offset=offset, length=25)
    expected = torch.tensor([sample(x, k, numerator) for k in range(offset, offset+25)], dtype=x.dtype)
    torch.testing.assert_close(got, expected, rtol=0., atol=1.e-14)


@pytest.mark.parametrize("move", tr.SPEEDS)
@pytest.mark.parametrize("hz", (80, 440, 1013, 8021, 16000))
def test_passband_frequency_and_phase(move, hz):
    w = 2.*math.pi*hz/tr.RATE
    t = torch.arange(tr.LENGTH, dtype=torch.double)
    x = torch.sin((t-tr.WARM)*w)
    y = tr.read_file(x, move, length=512)
    reference = torch.sin(t[:512]*tr.SPEEDS[move]*w/25.)
    assert (y-reference).abs().max() < 1.e-4


@pytest.mark.parametrize("hz", (21250., 21600., 21940.))
def test_speedup_alias_suppression(hz):
    t = torch.arange(tr.LENGTH, dtype=torch.double)
    x = torch.sin(t*(2.*math.pi*hz/tr.RATE))
    y = tr.read_file(x, "faster", length=4096)
    assert y.abs().max() < .002


@pytest.mark.parametrize("move,period", [("beat", 22050), ("half_beat", 11025)])
def test_period_and_seam(move, period):
    x = signal()[0]
    y = tr.read_file(x, move)
    assert torch.equal(y[:-period], y[period:])
    assert y[0] == x[tr.WARM]
    assert torch.equal(y[127:period], x[tr.WARM-period+127:tr.WARM])
    for j in range(1, 127):
        a = math.cos(.5*math.pi*j/127)**2
        assert abs(float(y[j]) - a*float(x[tr.WARM+j]) - (1.-a)*float(x[tr.WARM-period+j])) < 2.e-15


@pytest.mark.parametrize("move", tr.MOVES)
def test_unaffected_history_and_sufficient_unscored_tail(move):
    x = signal()
    moved = tr.read_file(x, move, length=tr.SAMPLES+tr.GUARD)
    z = tr._input(x, moved)
    assert tr.GUARD >= 2*tr.data.HOP
    assert z.shape == x.shape
    assert torch.equal(z[..., :tr.WARM], x[..., :tr.WARM])
    assert torch.equal(z[..., tr.WARM:tr.WARM+moved.size(-1)], moved)
    assert torch.count_nonzero(z[..., tr.WARM+moved.size(-1):]) == 0
    for start, length in tr.WINDOWS.values():
        assert 0 <= start < start+length <= tr.SAMPLES


def test_reverse_needs_no_future_input():
    x = signal()
    got = tr.read_file(x, "reverse")
    assert torch.equal(got, x[:, tr.WARM-tr.SAMPLES:tr.WARM].flip(-1))
    x[:, tr.WARM:] = 0
    assert torch.equal(got, tr.read_file(x, "reverse"))


@pytest.mark.parametrize("move", tr.MOVES)
def test_minimal_valid_footprint(move):
    x = torch.ones(128*2+22050, dtype=torch.float64)
    cue = 22050
    assert tr.read_file(x, move, cue=cue, length=1).item() == pytest.approx(1.)
    if move in tr.PERIODS:
        with pytest.raises(ValueError):
            tr.read_file(x[:cue+127], move, cue=cue, length=1)
        with pytest.raises(ValueError):
            tr.read_file(x, move, cue=tr.PERIODS[move]-1, length=1)
    elif move in tr.SPEEDS:
        for cue_bad in (63, len(x)-64):
            with pytest.raises(ValueError):
                tr.read_file(x, move, cue=cue_bad, length=1)
    else:
        assert tr.read_file(x[:cue], move, cue=cue, length=cue).shape == (cue,)
        with pytest.raises(ValueError):
            tr.read_file(x, move, cue=cue, length=cue, offset=1)


@pytest.mark.parametrize("x", [None, 2., torch.empty(0), torch.ones(3, dtype=torch.int64),
                               torch.zeros(128, dtype=torch.bfloat16), torch.tensor(1.)])
def test_bad_file(x):
    with pytest.raises(ValueError):
        tr.read_file(x, "reverse", cue=1, length=1)


@pytest.mark.parametrize("move", [None, False, "", "normal", "half", [], 2])
def test_bad_move(move):
    with pytest.raises(ValueError):
        tr.read_file(torch.ones(3), move, cue=1, length=1)


@pytest.mark.parametrize("options", [
    dict(offset=-1), dict(offset=.5), dict(offset=True), dict(offset=2**56), dict(length=0),
    dict(length=-1), dict(length=128.), dict(cue=False), dict(cue=0), dict(cue=-1), dict(cue=257),
])
def test_bad_indices(options):
    with pytest.raises(ValueError):
        tr.read_file(torch.ones(256), "reverse", **(dict(cue=256, length=1) | options))


def test_error_identity():
    x = signal(torch.float32)[:, :100]
    names = torch.stack((x, -x, x*.25))
    goal = tr._complete(x, torch.zeros_like(names))
    result = tr._totals(goal, tr._complete(x, names))
    p = x.double().square().sum().item()
    assert result["errors"] == pytest.approx([p, p, p/16, 0., p/16])
    assert result["gram"][0] == pytest.approx([p, -p, p/4])


def test_input_duration():
    for a, b in ((1, tr.SAMPLES+tr.GUARD), (tr.LENGTH, tr.SAMPLES)):
        with pytest.raises(ValueError):
            tr._input(torch.zeros(2, a), torch.zeros(2, b))


def test_cpu_cannot_evaluate_files():
    with pytest.raises(ValueError):
        tr._validate(torch.ones(2, tr.LENGTH), (2, tr.LENGTH))
    with pytest.raises(ValueError):
        tr._outputs({"joint": None}, torch.ones(2, tr.LENGTH))
