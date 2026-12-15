"""Synthetic checks of control semantics with no model or recording access."""
import itertools
import math

import pytest
import torch

from stemgenrt import linked_faders as control


def signals(n, dtype):
    rng = torch.Generator().manual_seed(n)
    return [torch.randn(*shape, n, generator=rng, dtype=dtype)
            for shape in ((2,), (3, 2), (3, 2))]


def reference(values):
    a, b, v, o = values
    lower, upper = sorted((a, b))
    low, high = sorted((v, o))
    gap = lower - high if lower > high else upper - low if upper < low else 0.
    r = (a + b) / 2 - o
    rho = math.hypot(.5 * (a - b), v - o)
    weight = 0. if abs(r) <= 4 * rho else (1 - (4 * rho / r) ** 2) ** 2
    return weight, gap


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("gains", list(itertools.product((0., .5, 1.), repeat=4)))
def test_static(dtype, gains):
    dry, base, flt = signals(47, dtype)
    g = torch.tensor(gains, dtype=dtype).view(1, 4, 1).expand(-1, -1, 47)
    got = control.mixes(dry, base, flt, g)
    alpha, gap = reference(gains)
    for part, expected in zip(control.controls(g), (alpha, gap), strict=True):
        torch.testing.assert_close(part, torch.full_like(part, expected))
    mix = lambda x: sum([x[i] * gains[i] for i in range(3)] + [(dry - x.sum(0)) * gains[3]])
    fixed, changed = mix(base), mix(flt)
    expected = [fixed, changed, (1-alpha) * fixed + alpha * changed,
                fixed + gap * (flt[:2] - base[:2]).sum(0)]
    for v, correct in zip(got.values(), expected, strict=True):
        torch.testing.assert_close(v[0], correct)
    if alpha == 0:
        assert torch.equal(got["release"], got["narrow"])
    if gap == 0:
        assert torch.equal(got["release"], got["gap"])
    if len(set(gains)) == 1:
        assert all(torch.equal(m[0], dry * gains[0]) for m in got.values())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("n", [1, 13, 63, 127, 128, 129, 511, 2047])
def test_callback_boundaries(n, dtype):
    x, a, b = signals(n, dtype)
    g = torch.rand(5, 4, n, generator=torch.Generator().manual_seed(312), dtype=dtype)
    g[0, 2:] = 1.
    g[1, 1] = g[1, 0]
    flip = lambda q: q.flip(-2)
    left = control.mixes(x, a, b, g)
    right = control.mixes(x, a, b, 1 - g)
    reverse = control.mixes(flip(x), flip(a), flip(b), g)
    quieter = control.mixes(x, a, b, g * .5)
    chunks = [control.mixes(*values) for values in zip(*(t.split(17, dim=-1) for t in (x, a, b, g)), strict=True)]
    for k, result in left.items():
        torch.testing.assert_close(result + right[k], x.expand_as(result))
        torch.testing.assert_close(flip(result), reverse[k], rtol=0, atol=0)
        torch.testing.assert_close(.5 * result, quieter[k])
        torch.testing.assert_close(result, torch.cat([v[k] for v in chunks], -1), rtol=1.e-6, atol=1.e-6)
    expected = torch.tensor([reference(row) for row in g.transpose(1, 2).reshape(-1, 4).tolist()], dtype=dtype)
    observed = torch.stack(control.controls(g), -1).reshape(-1, 2)
    torch.testing.assert_close(observed, expected, rtol=1.e-5, atol=2.e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_movements(dtype):
    g = control.gestures(device="cpu", dtype=dtype)
    assert g.shape == (11, 4, 65536) and g.dtype == dtype and 0 <= g.min() <= g.max() <= 1
    assert control.MOVES[:4] == ("sweep", "kill", "stagger", "cross")
    assert g[1, 0, 8191] == 1 and g[1, 0, 8411] == 0 and g[1, 0, 51088] == 1
    alpha, gap = control.controls(g)
    assert not alpha[4:9].any() and not gap[4:9].any()
    assert torch.count_nonzero((alpha[2] > 0) & (alpha[2] < 1)) > 1000
    assert torch.count_nonzero((alpha[9] > 0) & (alpha[9] < 1)) > 1000
    assert torch.count_nonzero(gap[2]) > torch.count_nonzero(alpha[2])
    for i in (0, 1, 3):
        assert torch.equal(gap[i], g[i, 0] - g[i, 3])
        assert torch.equal(alpha[i], (gap[i] != 0).to(dtype))


@pytest.mark.parametrize("x", [0, 1, 2, 3])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), "length", "precision", "rank"])
def test_validation(x, bad):
    values = [*signals(128, torch.float32), torch.ones(2, 4, 128)]
    if bad == "rank":
        values[x] = values[x].unsqueeze(0)
    elif bad == "length":
        values[x] = values[x][..., :-1]
    elif bad == "precision":
        values[x] = values[x].double()
    else:
        values[x].flatten()[0] = bad
    with pytest.raises(ValueError):
        control.mixes(*values)


@pytest.mark.parametrize("gain", [-.01, 1.002, -1, 2])
def test_outside_gain_range(gain):
    with pytest.raises(ValueError):
        control.controls(torch.full((1, 4, 128), gain, dtype=torch.float32))
