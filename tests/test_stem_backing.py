"""The tests differentiate synthetic waveform errors. No model is trained."""
from collections import Counter

import pytest
import torch

from stemgenrt import stem_backing as h

W = h.WARM
N = h.LENGTH


def draw(*shape, seed=441, dtype=torch.float64):
    return torch.randn(shape, dtype=dtype, generator=torch.Generator().manual_seed(seed))


def test_registered_schedule():
    assert h.STEPS == 2240 and h.layout(1) is None
    rows = [h.layout(i) for i in range(2, h.STEPS+1)]
    assert all(r["first"] != r["second"] and (r["second"]-r["first"])%4 == 2 for r in rows)
    assert all(r["views"] == 4 for r in rows)
    for key, side in (("first", "left"), ("second", "right")):
        counts = Counter((r[key], r[side+"_cut"]) for r in rows)
        assert len(counts) == 8 and set(counts.values()) == {279, 280}
        for r in rows:
            assert {r[side+"_cut"], r[side+"_fade"]} == {16384, 49152}
    p = h.config()
    assert p["history"] == "single-stem-and-full" and p["view_rows"] == [[7, 8], [9, 10]]
    assert p["logs"] == list(h.COLUMNS) and len(set(h.COLUMNS)) == 12
    assert p["input_rows"] == [0, 2] and p["teaching_weight"] == h.TRANSFER


@pytest.mark.parametrize("step", [-1, 0, True, False, 1., None, "2", 2241, .25])
def test_step(step):
    with pytest.raises(ValueError):
        h.layout(step)
    with pytest.raises(ValueError):
        h.geometry(torch.zeros(2, 4, 2, N), step)


@pytest.mark.parametrize("step", [2, 3, 4, 5, 6, 7, 8, 9, 2239, 2240])
def test_physical_inputs(step):
    x = draw(7, 2, N+W, dtype=torch.float32)
    t = draw(2, 4, 2, N+W, seed=413, dtype=torch.float32)
    before, labels = x.clone(), t.clone()
    assert h.training_batch(x, t, 1) is x
    a = h.training_batch(x, t, step)
    assert torch.equal(a[:7], x) and torch.equal(before, x) and torch.equal(labels, t)
    assert a.shape == (11, 2, N+W)
    plain = a[:4:2]
    views = a[7:].reshape(2, 2, 2, N+W)
    mask, g, fallback = h.geometry(t, step)
    assert not fallback.any()
    assert g.shape == (2, 1, 1, W+N) and g.min() == 0. and g.max() == 1.
    assert torch.all(g[..., :W] == 1.)
    assert mask.shape == (2, 4, 1, 1) and (mask.sum(1) == 1).all()
    short = h.geometry(t[..., W:], step)
    assert torch.equal(mask, short[0]) and torch.equal(fallback, short[2])
    assert torch.equal(short[1], g[..., W:])
    record = h.layout(step)
    for k, (key, side) in enumerate((("first", "left"), ("second", "right"))):
        i = record[key]
        assert mask[k, i].item()
        lo, hi = record[side+"_cut"], record[side+"_fade"]
        delta = g[k, 0, 0].diff()
        assert (delta.abs() > .5).sum() == 1 and delta[W+lo-1].abs() == 1.
        ramp = g[k, 0, 0, W+hi-4096:W+hi+4096]
        assert len(ramp) == 8192 and (ramp[0]-ramp[-1]).abs() == 1.
        assert (ramp.diff().abs() < .0003).all()
        assert (ramp.diff() >= 0.).all() if lo < hi else (ramp.diff() <= 0.).all()
        assert torch.equal(views[k, 1, :, :W], t[k, i, :, :W])
        torch.testing.assert_close(views[k].sum(0)-plain[k], t[k, i], rtol=2.e-6, atol=2.e-6)
    assert torch.all(g.square()+(1.-g).square() >= .5-1.e-7)
    gt = h.references(t, mask, g)
    assert gt.shape == (2, 2, 4, 2, W+N)
    torch.testing.assert_close(h.decode(gt, mask, g), t, rtol=1.e-6, atol=1.e-6)
    discrepancy = x[:4:2]-t.sum(1)
    torch.testing.assert_close(views-gt.sum(2), torch.cat((g, 1.-g), 1)*discrepancy[:, None],
                               rtol=2.e-6, atol=2.e-6)
    # Each original has two companions and the original seven rows are fixed.
    x[0] += 1.
    y = h.training_batch(x, t, step)
    assert torch.equal(y[9:11], a[9:11]) and not torch.equal(y[7:9], a[7:9])


@pytest.mark.parametrize("step", [2, 3, 6, 811, 2238])
def test_named_source_uses_scored_energy(step):
    t = torch.zeros(2, 4, 2, W+N)
    r = h.layout(step)
    preferred = r["first"]
    # A loud history cannot win a silent scored interval. Break ties by index.
    t[0, preferred, :, :W] = 5000.
    expected = (preferred+1)%4
    t[0, expected, :, W:] = .5
    mask, g, changes = h.geometry(t, step)
    assert mask[0, expected] and mask[1, r["second"]] and changes.tolist() == [True, False]
    t[0, preferred, :, W:] = .1
    mask2, g2, changes = h.geometry(t, step)
    assert mask2[0, preferred] and not changes.any() and torch.equal(g, g2)
    t[:, :, :, W:] = 0.
    t[0, [(preferred+1)%4, (preferred+2)%4], :, W:] = .7
    mask3, _, _ = h.geometry(t, step)
    assert mask3[0, min((preferred+1)%4, (preferred+2)%4)]


def simple_levels(x):
    values = x.reshape(*x.shape[:-3], 4, 2, 16, 4096)
    return values.square().sum((-4, -3, -1))/(4.*2.*4096.)


@pytest.mark.parametrize("step", [2, 5, 8, 2240])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_direct_against_independent_measurement(step, dtype):
    t = draw(2, 4, 2, N, dtype=dtype)
    y = draw(*t.shape, seed=773, dtype=dtype)
    parts = draw(2, 2, 4, 2, N, seed=323, dtype=dtype)
    mask, g, _ = h.geometry(t, step)
    measured = h.terms(y, parts, t, step)
    anchor = t*mask.to(dtype)
    rest = t-anchor
    first = anchor+g*rest
    second = anchor+(1.-g)*rest
    scale = simple_levels(t)
    normal = scale+.01*scale.mean(-1, keepdim=True)
    labels = torch.stack((first, second), 1)
    expected = torch.log1p(4.*simple_levels(parts-labels)/(
        simple_levels(labels)+.01*normal[:, None])).mean()
    check = simple_levels(parts.sum(1)-y-anchor)
    null = torch.log1p((8./3.)*check/(.1*normal+simple_levels(anchor))).mean()
    torch.testing.assert_close(measured[0], expected)
    torch.testing.assert_close(measured[1], null)
    h.check_log(step, measured[3].tolist())
    assert torch.isfinite(measured[3]).all() and not measured[3].requires_grad
    flipped = h.decode(parts.flip(1), mask, 1.-g)
    torch.testing.assert_close(flipped, h.decode(parts, mask, g))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_identity_uses_all_three_paths(dtype):
    t = draw(2, 4, 2, N, dtype=dtype)
    y = draw(*t.shape, seed=243, dtype=dtype).requires_grad_()
    views = draw(2, 2, 4, 2, N, seed=381, dtype=dtype).requires_grad_()
    direct, identity, transfer, _ = h.terms(y, views, t, 2)
    a, b = torch.autograd.grad(identity, (y, views))
    assert float(a.norm()) > 0.
    assert torch.equal(b[:, 0], -a) and torch.equal(b[:, 1], -a)
    da, db = torch.autograd.grad(direct, (y, views), allow_unused=True)
    assert da is None and float(db.norm()) > 0.
    ta, tb = torch.autograd.grad(transfer, (y, views), allow_unused=True)
    assert tb is None and torch.isfinite(ta).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("step", [2, 6, 2240])
def test_midpoint_supervision(step, dtype):
    t = draw(2, 4, 2, N, dtype=dtype)
    mask, g, _ = h.geometry(t, step)
    views = h.references(t, mask, g).requires_grad_()
    noise = draw(*t.shape, seed=730, dtype=dtype)
    y = (t+noise-noise.mean(1, keepdim=True)).requires_grad_()
    direct, _, transfer, logged = h.terms(y, views, t, step)
    a, b = torch.autograd.grad(transfer, (y, views), allow_unused=True)
    assert b is None and float(direct.detach()) == 0. and float(transfer.detach()) > 0.
    assert logged[8] == 1. and logged[9] > 0.
    torch.testing.assert_close(logged[6], .25*logged[3], rtol=1.e-5, atol=1.e-7)
    torch.testing.assert_close(logged[6], logged[7])
    assert ((a*(y.detach()-t)).sum((1, 2, 3)) > 0.).all()
    torch.testing.assert_close(a.sum(1), torch.zeros_like(a[:, 0]), atol=1.e-9, rtol=1.e-6)
    # Perfect ordinary labels cannot accept a harmful teaching direction.
    shifted = views.detach()+noise[:, None]
    exact = t.clone().requires_grad_()
    _, _, wrong, evidence = h.terms(exact, shifted, t, step)
    assert evidence[8] == 0. and evidence[9] == 0. and wrong.detach() == 0.
    assert not torch.autograd.grad(wrong, exact)[0].count_nonzero()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("step", [1, 2, 3, 2240])
def test_all_quiet(step, dtype):
    y = torch.zeros(7 if step == 1 else 11, 4, 2, N, dtype=dtype, requires_grad=True)
    t = torch.zeros(2, 4, 2, N, dtype=dtype)
    value, logged = h.additional(y, t, step)
    h.check_log(step, logged)
    assert logged == [0.]*len(h.COLUMNS)
    if step == 1:
        assert value is None
    else:
        assert value.detach() == 0. and not torch.autograd.grad(value, y)[0].count_nonzero()


@pytest.mark.parametrize("j", range(12))
@pytest.mark.parametrize("bad", [float("inf"), float("nan"), -1., 1, True, None])
def test_require_finite_logs(j, bad):
    values = [0.]*len(h.COLUMNS)
    values[j] = bad
    with pytest.raises(ArithmeticError):
        h.check_log(11, values)


@pytest.mark.parametrize("j,bad", [(8,.1), (8,1.1), (9,.5), (11,.5), (11,3.), (7,.5)])
def test_inconsistent(j, bad):
    values = [0.]*len(h.COLUMNS)
    values[j] = bad
    with pytest.raises(ArithmeticError):
        h.check_log(11, values)


def test_reject():
    x = torch.zeros(7, 2, W+N)
    t = torch.zeros(2, 4, 2, W+N)
    y = torch.zeros(11, 4, 2, N)
    for a, b in ((x[:-1],t), (x,t[:1]), (x,t.double()), (x[..., W:],t),
                 (x,t.clone().requires_grad_()),(x.clone().requires_grad_(),t)):
        with pytest.raises(ValueError):
            h.training_batch(a, b, 2)
    for a, b in ((y,t),(y[1:],t[...,W:]),(y.double(),t[...,W:])):
        with pytest.raises(ValueError):
            h.additional(a, b, 2)
    with pytest.raises(ArithmeticError):
        h.check_log(1, [1.]*len(h.COLUMNS))
    with pytest.raises(ArithmeticError):
        h.check_log(2, [])
