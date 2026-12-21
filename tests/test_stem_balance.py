"""Check the direction calculation on synthetic vectors with no model updates."""
import math

import numpy as np
import pytest
import torch

from stemgenrt import stem_balance as policy


@pytest.mark.parametrize("c", [-.99999, -.99, -.95, -.8, -.4, -.175, -.1, -.001, 0., .25, .75, .98, 1.])
@pytest.mark.parametrize("lengths", [(1., 1.), (.08, 821.), (500., .22), (2.e-8, 2.e-6)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_direction(c, lengths, dtype):
    na, nb = lengths
    x = torch.tensor([na, 0.], dtype=dtype)
    y = torch.tensor([nb*c, nb*math.sqrt(1.-c*c)], dtype=dtype)
    z, info = policy.direction(x, y)
    first = np.array([1., 0.])
    second = np.array([c, math.sqrt(1.-c*c)])
    r = .175 if c >= 0. else .175-.825*c
    answer = first + r*second
    answer *= np.linalg.norm(na*first+nb*second)/np.linalg.norm(answer)
    np.testing.assert_allclose(z.numpy(), answer, rtol=2.e-4, atol=2.e-9)
    assert z.dtype == dtype and info.dtype == torch.float64 and len(info) == 8
    assert info[2].item() == pytest.approx(c, abs=1.e-6)
    assert info[3].item() == pytest.approx(r, abs=1.e-6)
    assert torch.dot(x, z) >= 0. and torch.dot(y, z) >= 0.
    assert info[4].item() == pytest.approx(info[5].item(), rel=2e-6)
    details = policy.movement(x, y, z, -x)
    assert details[1].item() == pytest.approx(-1.)
    assert details[2].item() == pytest.approx(-c, abs=1e-6)
    policy.check_log(2, torch.cat((info, details)).tolist()*2)


@pytest.mark.parametrize("seed", range(10))
def test_independent_norms_and_inner_products(seed):
    rng = np.random.default_rng(seed)
    a, b, d = [rng.normal(size=151) for _ in range(3)]
    b[:60] -= a[:60]
    x, y, update = [torch.from_numpy(v) for v in (a, b, d)]
    z, record = policy.direction(x, y)
    after = policy.movement(x, y, z, update)
    def cos(left, right):
        return (left@right)/(np.linalg.norm(left)*np.linalg.norm(right))
    k = .175 + .825*max(0., -cos(a, b))
    aim = a/np.linalg.norm(a) + k*b/np.linalg.norm(b)
    aim *= np.linalg.norm(a+b)/np.linalg.norm(aim)
    np.testing.assert_allclose(record.numpy(), [np.linalg.norm(a), np.linalg.norm(b), cos(a,b), k,
                       np.linalg.norm(a+b), np.linalg.norm(aim), cos(a,aim), cos(b,aim)], rtol=1.e-9)
    np.testing.assert_allclose(after.numpy(), [np.linalg.norm(d), cos(a,d), cos(b,d),
                       np.linalg.norm(aim-a-b)/np.linalg.norm(a+b)], rtol=1.e-9)
    for scale in (.01, 1., 42.):
        actual, _ = policy.direction(x*scale, y*scale)
        torch.testing.assert_close(actual, z*scale, rtol=1.e-9, atol=1.e-12)


@pytest.mark.parametrize("values", [(0., 1.), (1., 0.), (0., 0.)])
def test_disabled_direction(values):
    x, y = [torch.tensor([a, 0.]) for a in values]
    z, info = policy.direction(x, y)
    assert torch.equal(z, x+y) and torch.isfinite(info).all()
    assert info[2] == info[3] == 0.
    if any(values):
        q = policy.movement(x, y, z, torch.zeros_like(x))
        policy.check_log(3, torch.cat((info, q)).tolist()*2)


def test_reject_ambiguous_opposition():
    x = torch.tensor([2., 3.])
    with pytest.raises(ArithmeticError):
        policy.direction(x, -x*3.)


@pytest.mark.parametrize("issue", ["matrix", "short", "dtype", "inf", "nan", "long", "graph", "empty"])
def test_bad_pair(issue):
    x, y = torch.ones(3), torch.ones(3)
    if issue == "matrix":
        x, y = x[None], y[None]
    elif issue == "short":
        x = x[:1]
    elif issue == "dtype":
        y = y.double()
    elif issue in ("inf", "nan"):
        x[0] = float(issue)
    elif issue == "long":
        x, y = x.long(), y.long()
    elif issue == "graph":
        y.requires_grad_(True)
    elif issue == "empty":
        x, y = x[:0], y[:0]
    with pytest.raises((ValueError, ArithmeticError)):
        policy.direction(x, y)


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("field", range(12))
def test_reject_corrupt_log(side, field):
    x = torch.tensor([1., 2.])
    y = torch.tensor([3., -2.])
    z, info = policy.direction(x, y)
    row = torch.cat((info, policy.movement(x, y, z, x))).tolist()*2
    policy.check_log(2, row)
    row[side*12+field] = float("nan")
    with pytest.raises(ValueError):
        policy.check_log(2, row)


@pytest.mark.parametrize("i,v", [(0, -1.), (1, -1.), (2, -1.2), (3, .9), (4, -2.), (5, 1.),
                                 (6, -.5), (7, -.5), (8, -.1), (9, 2.), (10, -3.), (11, 4.)])
def test_wrong_direction_evidence(i, v):
    x = torch.tensor([2., 0.])
    y = torch.tensor([0., 3.])
    z, r = policy.direction(x, y)
    data = torch.cat((r, policy.movement(x, y, z, x+y))).tolist()*2
    policy.check_log(2, data)
    data[i] = v
    with pytest.raises(ArithmeticError):
        policy.check_log(2, data)


def test_distinct_first_step():
    policy.check_log(1, [0.]*policy.LOG_WIDTH)
    with pytest.raises(ValueError):
        policy.check_log(1, [1.]*policy.LOG_WIDTH)
    for bad in (True, -1, 1.):
        with pytest.raises(ValueError):
            policy.check_log(bad, [0.]*policy.LOG_WIDTH)


def test_six_terms_preserve_the_total():
    scalars = torch.linspace(.1, .6, steps=6, dtype=torch.float64, requires_grad=True)
    music, edit = policy.objectives(*scalars.unbind())
    first, = torch.autograd.grad(music, scalars, retain_graph=True)
    second, = torch.autograd.grad(edit, scalars)
    target = torch.tensor([.8, .2, .3375, .1125, .15, .75], dtype=torch.float64)
    torch.testing.assert_close(first+second, target)
    assert not torch.count_nonzero(first*second)
    assert first.sum().item() == pytest.approx(policy.MUSIC)
    assert second.sum().item() == pytest.approx(policy.EDITS)
    assert policy.RATIO == pytest.approx(.175)
