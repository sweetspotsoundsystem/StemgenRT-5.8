"""No parameter updates. Check the isolated waveform objectives directly."""
import pytest
import torch
from stemgenrt import stem_parts as h


def drawn(shape, dtype=torch.float64, seed=563):
    return torch.randn(shape, dtype=dtype, generator=torch.Generator().manual_seed(seed))


def partial_labels(y):
    a = torch.zeros_like(y)
    b = torch.zeros_like(y)
    a[:, [0, 3]] = y[:, [0, 3]]
    b[:, [1, 2]] = y[:, [1, 2]]
    return torch.stack((a, b), 1)


def test_schedule_and_membership():
    assert h.STEPS == 2240
    assert h.layout(1) is None
    assert all(h.layout(j) == dict(update=j, first=7, second=9, views=4) for j in range(2, 2241))
    assert h.config()["membership"] == [0, 1, 1, 0]
    assert h.config()["view_rows"] == [[7, 8], [9, 10]]
    assert h.config()["input_rows"] == [0, 2]
    assert h.config()["logs"] == list(h.COLUMNS) and len(set(h.COLUMNS)) == 8


@pytest.mark.parametrize("step", [-1, 0, True, False, 1., None, "2", 2241, .25])
def test_step(step):
    with pytest.raises(ValueError):
        h.layout(step)
    with pytest.raises(ValueError):
        h.check_log(step, [0.]*8)


@pytest.mark.parametrize("step", [1, 2, 1120, 2240])
def test_complete_inputs(step):
    t = drawn((2, 4, 2, 153600), torch.float)
    x = drawn((7, 2, 153600), torch.float, seed=912)
    p = x.clone()
    q = t.clone()
    batch = h.training_batch(x, t, step)
    assert torch.equal(x, p) and torch.equal(t, q)
    assert torch.equal(batch[:7], x)
    assert not batch.requires_grad and batch.dtype == x.dtype
    if step == 1:
        assert batch is x
        return
    assert batch.shape == (11, 2, 153600)
    for i in (0, 1):
        a, b = batch[7+2*i:9+2*i]
        assert torch.equal(a, t[i, 0]+t[i, 3])
        assert torch.equal(b, t[i, 1]+t[i, 2])
        torch.testing.assert_close(a+b, t[i].sum(0))
    assert torch.equal(batch[7:, :, h.WARM:], h.split(t[..., h.WARM:]))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_independent_measurement(dtype):
    y = drawn((2, 4, 2, 65536), dtype)
    partial = drawn((2, 2, 4, 2, 65536), dtype, seed=8)
    full = drawn(y.shape, dtype, seed=11)
    direct, change, stats = h.terms(full, partial, y)
    truth = partial_labels(y)
    with torch.no_grad():
        matches = torch.stack((partial[:, 0, 0], partial[:, 1, 1],
                               partial[:, 1, 2], partial[:, 0, 3]), 1)
        avg = (full+matches)/2.
        projected = avg + (full.sum(1)-avg.sum(1)).unsqueeze(1)/4.
        torch.testing.assert_close(projected.sum(1), full.sum(1))
        before, after, confidence, diffs, p, q = [], [], [], [], [], []
        for i in range(2):
            for j in range(16):
                r = slice(j*4096, (j+1)*4096)
                energy = lambda x:x[i, ..., r].square().mean()
                level = (energy(y)+.01*y[i].square().mean()).clamp_min(1.e-10)
                for k in (0, 1):
                    scale = (energy(truth[:, k])+.01*level).clamp_min(1.e-10)
                    p.append(torch.log1p(4.*energy(partial[:, k]-truth[:, k])/scale))
                a, b = energy(full-y), energy(projected-y)
                w = max(0., float(a-b))/float(a+.01*level)
                before.append(a)
                after.append(b)
                confidence.append(w)
                diff = energy(projected-full)
                diffs.append(diff)
                q.append(w*torch.log1p(16.*diff/level))
        err, alt = torch.stack(before), torch.stack(after)
        expected = torch.stack((torch.stack(p).mean(), torch.stack(q).mean(),
                     (err>alt).to(dtype).mean(), torch.tensor(confidence,dtype=dtype).mean(),
                     err.mean(), alt.mean(), torch.minimum(err,alt).mean(), torch.stack(diffs).mean()))
        torch.testing.assert_close(direct, expected[0])
        torch.testing.assert_close(change, expected[1])
        torch.testing.assert_close(stats, expected)
        h.check_log(2, stats.tolist())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("seed", [1, 41, 617])
def test_gradient_is_one_way_and_helpful(seed, dtype):
    y = drawn((2, 4, 2, 65536), dtype, seed=seed)
    partial = partial_labels(y)+.2*drawn((2, 2, 4, 2, 65536), dtype, seed=seed+3)
    partial[..., :8192] *= 12.
    partial.requires_grad_()
    full = (y+drawn(y.shape, dtype, seed=seed+1)).requires_grad_()
    direct, change, stats = h.terms(full, partial, y)
    assert 0. < stats[2] < 1. and 0. < stats[3] < stats[2]
    assert stats[6] < stats[4] and stats[6] < stats[5]
    a, b = torch.autograd.grad(change, (full, partial), allow_unused=True)
    c, d = torch.autograd.grad(direct, (full, partial), allow_unused=True)
    assert b is None and c is None and not stats.requires_grad
    assert torch.isfinite(a).all() and torch.isfinite(d).all()
    assert torch.count_nonzero(a[..., :8192]) == 0
    assert (d.square().sum((0, 3, 4)) > 0.).all()
    assert a.sum(1).abs().max() < 1.e-9
    # Check directional agreement separately for every section of both tracks.
    v = (a*(full.detach()-y)).reshape(2, 4, 2, 16, 4096).sum((1, 2, 4))
    assert (v >= 0.).all() and torch.all(v[:, 2:] > 0.)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_silence_and_constant_offset(dtype):
    full = torch.zeros((2, 4, 2, 65536), dtype=dtype)
    target = torch.zeros_like(full)
    part = partial_labels(target)
    for bias in (0., .125, 1.):
        group = (part+bias).requires_grad_()
        x = full.clone().requires_grad_()
        a, b, c = h.terms(x, group, target)
        assert (a>0.) == (bias>0.) and b == 0.
        assert torch.count_nonzero(c[1:]) == 0
        dx, dy = torch.autograd.grad(a+b, (x, group))
        assert torch.count_nonzero(dx) == 0
        assert torch.isfinite(dy).all()
        h.check_log(140, c.tolist())


@pytest.mark.parametrize("index", range(4))
def test_keeps_only_present_estimate(index):
    y = drawn((2, 4, 2, 65536))
    other = partial_labels(y)
    full = (y+drawn(y.shape, seed=5)).requires_grad_()
    gold = h.terms(full, other, y)
    group = 1 if index in (0, 3) else 0
    other[:, group, index] += 7.
    a, b, stats = h.terms(full, other, y)
    assert a>gold[0] and b == gold[1] and torch.equal(stats[1:], gold[2][1:])


@pytest.mark.parametrize("step", [1, 2, 141, 2240])
def test_rows_and_logs(step):
    y = drawn((7 if step==1 else 11, 4, 2, 65536), torch.float32).requires_grad_()
    t = drawn((2, 4, 2, 65536), torch.float32, seed=777)
    extra, info = h.additional(y, t, step)
    if step == 1:
        assert extra is None and info == [0.]*8
    else:
        a, b, c = h.terms(y[:4:2], y[7:].unflatten(0, (2, 2)), t)
        assert torch.equal(extra, .5*a+b) and info == c.tolist()
        grad, = torch.autograd.grad(extra, (y,))
        occupied = [bool(x) for x in grad.abs().sum((1, 2, 3))]
        assert occupied == [True, False, True, False, False, False, False, True, True, True, True]
    h.check_log(step, info)


@pytest.mark.parametrize("i", range(8))
@pytest.mark.parametrize("invalid", [True, float("nan"), -1., float("inf")])
def test_invalid_log(i,invalid):
    x = [0.]*8
    x[i] = invalid
    with pytest.raises(ValueError):h.check_log(150, x)


@pytest.mark.parametrize("code", range(5))
def test_inconsistent_log(code):
    x = [0.]*8
    if code == 0:x[2] = 1.02
    if code == 1:x[3] = .1
    if code == 2:x[6] = .02
    if code == 3:x = x[:-1]
    if code == 4:x.append(0.)
    with pytest.raises(ValueError):h.check_log(2, x)


def test_misaligned_views():
    y = torch.zeros(2, 4, 2, 65536)
    p = partial_labels(y)
    x = torch.zeros(7, 2, 153600)
    t = torch.zeros(2, 4, 2, 153600)
    for z in (t[0], t[..., :-1], t[:, :2], t.int(), t.clone().requires_grad_()):
        with pytest.raises(ValueError):h.split(z)
        with pytest.raises(ValueError):h.training_batch(x,z,2)
    for z in (x[:6], x[..., :-1], x.double(), x.clone().requires_grad_()):
        with pytest.raises(ValueError):h.training_batch(z,t,2)
    for z in (p[:, :1], p[..., :-1], p.double(), p[:, :, :3]):
        with pytest.raises(ValueError):h.terms(y,z,y)
    for z in (y[0], y[..., :-1], y.double(), y.clone().requires_grad_()):
        with pytest.raises(ValueError):h.terms(y,p,z)
        with pytest.raises(ValueError):h.additional(torch.zeros(11,4,2,65536),z,2)
    with pytest.raises(ValueError):h.power(y[...,1:])
    with pytest.raises(ValueError):h.additional(torch.zeros(7,4,2,65536),y,2)
