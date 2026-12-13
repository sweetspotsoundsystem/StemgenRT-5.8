"""The diagnostic must leave the second Bass path, timestamps and thresholds alone."""
import base64
import hashlib
from itertools import permutations
import math
import zlib

import numpy as np
import pytest
import torch

from stemgenrt import bass_state_crossover as c


def state(batch=2):
    shapes = [list(shape) for shape in c.SHAPES]
    for i, shape in enumerate(shapes):
        shape[int(i in (1, 2))] *= batch
    return c.BandState(*(torch.linspace(0., 1., math.prod(shape)).reshape(shape) for shape in shapes))


def paired():
    s = state()
    independent = c.BandState(s.audio_history[:1].clone(), *(-v.clone() - 1 for v in state(1)[1:]))
    return s, independent


@pytest.mark.parametrize("mask", range(32))
def test_cross_layer_without_aliasing(mask):
    current, native = paired()
    a, b = c.clone(current), c.clone(native)
    out = c.replace(current, native, mask)
    assert all(x.data_ptr() != y.data_ptr() for x, y in zip(current, out))
    assert torch.equal(current.audio_history, out.audio_history)
    for layer in range(2):
        for index, field, size in [(0, 1, 17), (1, 2, 1)]:
            source = native if mask & (1 << (2*layer + index)) else current
            assert torch.equal(out[field][layer, :size], source[field][layer, :size])
            assert torch.equal(out[field][layer, size:], current[field][layer, size:])
    assert torch.equal(out[3][0], (native if mask & 16 else current)[3][0])
    assert torch.equal(out[3][1], current[3][1])
    for v in out:
        v.zero_()
    assert all(torch.equal(x, y) for x, y in zip(current + native, a + b))


@pytest.mark.parametrize("mask", [-1, 32, 1.0, False, True, None, "1"])
def test_bad_mask(mask):
    with pytest.raises(ValueError):
        c.replace(*paired(), mask)


@pytest.mark.parametrize("field", range(4))
@pytest.mark.parametrize("problem", ("rank", "precision", "nan", "infinite", "grad"))
@pytest.mark.parametrize("which", range(2))
def test_guard_fields(field, problem, which):
    pair = list(paired())
    values = list(pair[which])
    v = values[field]
    if problem == "rank":
        values[field] = v.unsqueeze(0)
    elif problem == "precision":
        values[field] = v.double()
    elif problem == "grad":
        v.requires_grad_()
    else:
        v.reshape(-1)[0] = float("inf" if problem == "infinite" else "nan")
    pair[which] = c.BandState(*values)
    with pytest.raises(ValueError):
        c.replace(*pair, 31)


@pytest.mark.parametrize("delta", [-0., .125])
def test_signed_zero_and_wrong_clock(delta):
    s, native = paired()
    native.audio_history[0, 0, 0] = delta
    with pytest.raises(ArithmeticError):
        c.replace(s, native, 0)


@pytest.mark.parametrize("index,lead", enumerate([0, 2, 8, 16, 32, 64]))
def test_primed_hop(index, lead):
    start, hop = c.boundary(lead)
    assert hop == [18433, 17921, 16385, 14337, 10241, 2049][index]
    assert (hop-1)*128 == start == 2359296-lead*32768


@pytest.mark.parametrize("value", [-1, 1, 3, 4, 32., 65, 72, False, None])
def test_wrong_lead(value):
    with pytest.raises(ValueError):
        c.boundary(value)


@pytest.mark.parametrize("bad", ["shape", "dtype", "order", "name", "hash", "nan", "gain", "fir", None])
def test_native_archive(tmp_path, bad):
    data = {k:np.zeros(shape, np.float32) for k, shape in zip(c.NAMES, c.SHAPES + c.EXTRA)}
    data[c.NAMES[-1]][0, 1, 2] = -0.
    if bad == "shape":
        data[c.NAMES[2]] = data[c.NAMES[2]].ravel()
    elif bad == "dtype":
        data[c.NAMES[1]] = data[c.NAMES[1]].astype(np.float64)
    elif bad == "order":
        data = dict(reversed(data.items()))
    elif bad == "name":
        data["extra"] = data.pop(c.NAMES[0])
    elif bad in ("nan", "gain", "fir"):
        data[c.NAMES[{"nan":1, "gain":4, "fir":5}[bad]]].ravel()[0] = np.nan if bad == "nan" else .25
    digest = hashlib.sha256(b"".join(v.tobytes() for v in data.values())).hexdigest()
    f = tmp_path / "snapshot.npz"
    np.savez(f, **data)
    if bad:
        with pytest.raises(ValueError):
            c.read_state(f, "0"*64 if bad == "hash" else digest, "cpu")
    else:
        s = c.read_state(f, digest, "cpu")
        assert tuple(tuple(x.shape) for x in s) == c.SHAPES
        assert all(not v.any() for v in s)


def test_bit_locations_and_no_moving_tolerance():
    native = torch.zeros((2, 65536))
    ref, trial = native.clone(), native.clone()
    ref[1, 0], ref[1, 1] = .25, .5
    trial[1, 0], trial[0, -1] = .25, .5
    # The error against zero lies between the fixed and candidate-scaled tolerances.
    trial[0, 5] = 2.0001e-5
    result = c.compare(native, ref, trial)
    assert [result[k] for k in ("original", "outside", "cleared", "retained", "introduced")] == [2,3,1,1,2]
    assert c.unpack(result["locations"]).nonzero()[0].tolist() == [0, 0, 1]
    assert c.unpack(result["locations"]).nonzero()[1].tolist() == [5, 65535, 0]
    assert result["peak"] == .5
    assert result["squared_error"] == pytest.approx(float(trial.double().square().sum()))


@pytest.mark.parametrize("mode", ["shape", "dtype", "nan", "grad"])
@pytest.mark.parametrize("index", range(3))
def test_comparison_inputs(mode, index):
    waves = [torch.zeros((2, 65536)) for _ in range(3)]
    if mode == "shape":
        waves[index] = waves[index][:, :-1]
    elif mode == "dtype":
        waves[index] = waves[index].double()
    elif mode == "grad":
        waves[index].requires_grad_()
    else:
        waves[index][1,-1] = torch.nan
    with pytest.raises(ValueError):
        c.compare(*waves)


@pytest.mark.parametrize("trailing,length", [(b"", 10), (b"", 16385), (b"extra", 16384), (zlib.compress(b""), 16384)])
def test_truncated_or_padded(trailing, length):
    with pytest.raises(ValueError):
        c.unpack(base64.b64encode(zlib.compress(b"a"*length) + trailing).decode())


@pytest.mark.parametrize("seed", range(7))
def test_exact_attribution_by_enumerating_orders(seed):
    values = np.random.default_rng(seed).integers(0, 131073, 32).tolist()
    expected = dict.fromkeys(c.ORDER, 0)
    for order in permutations(range(5)):
        mask = 0
        for index in order:
            nxt = mask | 1 << index
            expected[c.ORDER[index]] += values[mask] - values[nxt]
            mask = nxt
    assert c.contributions(values) == dict(orders=120, numerators=expected)


@pytest.mark.parametrize("counts", [[], [0]*31, [1]*33, [-1]*32, [False]*32, [131073]*32, [2.]*32])
def test_wrong_counts(counts):
    with pytest.raises(ValueError):
        c.contributions(counts)


@pytest.mark.parametrize("remaining,new,studio,expected",
                         [(10,1,0,True), (11,1,0,False), (1,1,1,False), (2,2,0,False), (0,0,0,True)])
def test_sufficiency(remaining, new, studio, expected):
    assert c.sufficient(100, remaining, new, studio) is expected


@pytest.mark.parametrize("counts", [(0,0,0,0), (10,2,3,0), (99,102,2,0), (131072,1,1,0),
                                    (11,11,-1,0), (120,0,0,False), (1.5,0,0,0)])
def test_invalid_counts(counts):
    with pytest.raises(ValueError):
        c.sufficient(*counts)


@pytest.mark.parametrize("mask", c.MASKS)
def test_filtered_snapshot_keeps_both_readouts_and_graph_ownership(mask):
    current, native = paired()
    gain = torch.tensor([[-0.], [.35]])
    delay = torch.linspace(-.2, .2, 128).view(2, 2, 32).repeat_interleave(2, -1)[..., 1:]
    assert delay.shape == (2, 2, 63) and not delay.is_contiguous()
    graph = (*current, gain, delay)
    saved = c.clone(graph)
    edited = c.replace(saved, native, mask)
    bare = c.replace(current, native, mask)
    assert type(saved) is type(edited) is tuple and len(saved) == len(edited) == 6
    assert all(c.identical(u, v) for u, v in zip(edited, (*bare, gain, delay), strict=True))
    assert c.state_errors(graph, native) == c.state_errors(current, native)
    assert c.state_errors(edited, native) == c.state_errors(bare, native)
    for src, snap, changed in zip(graph, saved, edited, strict=True):
        assert len({z.data_ptr() for z in (src, snap, changed)}) == 3
        assert c.identical(src, snap)
        old = snap.clone()
        src.fill_(17.)
        changed.fill_(4.)
        assert c.identical(snap, old)


@pytest.mark.parametrize("problem", ("missing", "extra", "list", "short", "gain_axis", "delay_axis",
                                     "dtype", "grad", "infinite", "nan", "not_tensor"))
def test_filtered_readout_guards(problem):
    current, native = paired()
    gain = torch.zeros(2, 1)
    delay = torch.zeros(2, 2, 63)
    if problem == "short":
        delay = delay[..., :-1]
    if problem == "gain_axis":
        gain = gain.T
    if problem == "delay_axis":
        delay = delay[:1]
    if problem == "dtype":
        gain = gain.double()
    if problem == "grad":
        delay.requires_grad_()
    if problem == "infinite":
        gain[1] = float("inf")
    if problem == "nan":
        delay[0, 1, 55] = float("nan")
    if problem == "not_tensor":
        delay = None
    full = (*current, gain, delay)
    if problem == "missing":
        full = full[:-1]
    if problem == "extra":
        full = (*full, gain)
    if problem == "list":
        full = list(full)
    with pytest.raises(ValueError):
        c.replace(full, native, 0)


@torch.inference_mode()
def test_real_filtered_specialist_restarts_from_copied_six_tensor_state():
    from stemgenrt.bass_agreement import BassAgreementGate
    from stemgenrt.filtered_bass import FilteredBassSeparator
    from stemgenrt.specialist import SpecialistSeparator

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(43128)
        bass = FilteredBassSeparator(SpecialistSeparator(source="bass").eval(),
                                     BassAgreementGate([.16, .1, .1, 0., 0.]))
        audio = .1 * torch.randn(2, 2, 512)
        state = bass.render(audio[..., :128].contiguous()).state
        state = bass.render(audio[..., 128:384].contiguous(), state).state
        assert type(state) is tuple and len(state) == 6
        c.validate_state(state, 2, audio.device)
        assert state[-1].count_nonzero() and state[-2].count_nonzero()
        snapshot = c.clone(state)
        native = c.clone(c.paths(snapshot, 0))
        for tensor in native[1:]:
            tensor.add_(.125)
        suffix = audio[..., 384:].contiguous()
        baseline = bass.render(suffix, state)
        identity = bass.render(suffix, c.replace(snapshot, native, 0))
        assert c.identical(baseline.deployed, identity.deployed)
        assert all(c.identical(x, y) for x, y in zip(baseline.state, identity.state, strict=True))
        crossed = bass.render(suffix, c.replace(snapshot, native, 31))
        assert c.identical(baseline.deployed[1], crossed.deployed[1])
        assert not c.identical(baseline.deployed[0], crossed.deployed[0])
        assert all(c.identical(a, b) for a, b in zip(state, snapshot, strict=True))
