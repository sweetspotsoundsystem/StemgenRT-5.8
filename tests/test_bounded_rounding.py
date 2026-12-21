"""Check bounded adjustments, representable steps, protected blocks and exact stereo residuals."""
import math

import numpy as np
import pytest
import torch

from stemgenrt import bounded_rounding as step
from stemgenrt import residual_rounding as before


def pack(x, first):
    d, b, v = first.unbind(-3)
    return torch.cat((first, (x - ((d + b) + v)).unsqueeze(-3)), -3)


def example(n, main, level):
    gen = torch.Generator().manual_seed(879 + main + n)
    x = torch.randn((2, n), generator=gen) * .075
    base = torch.randn((3, 2, n), generator=gen) * level
    raw = base + torch.randn((3, 2, n), generator=gen) * (.15 * level)
    if main < 3:
        base[main] += x
        raw[main] += x
    return x, pack(x, base), pack(x, raw)


def check(x, b, y):
    assert torch.isfinite(y).all() and y.shape == b.shape and y.dtype == torch.float32
    assert torch.equal(pack(x, y[..., :3, :, :]), y)
    change = y.double() - b.double()
    for center in (0., x.unsqueeze(-3).double()):
        # Paired reductions must visit the stereo samples in the same order.
        old = (b.double() - center).contiguous()
        actual = (y.double() - center).contiguous()
        assert ((change * (old + actual)).sum((-1, -2)) <= 0.).all()
        assert (actual.square().sum((-1, -2)) <= old.square().sum((-1, -2))).all()


@pytest.mark.parametrize("n", (1, 2, 127, 128, 129, 511, 1023, 1024, 1025, 3567, 32769))
@pytest.mark.parametrize("main", range(4))
@pytest.mark.parametrize("mode", step.MODES)
def test_physical_outputs(n, main, mode):
    x, base, new = example(n, main, .0001)
    previous, _ = before.protect(x, base, new)
    y, receipt = step.protect(x, base, new, mode=mode)
    total = (n + 1023)//1024
    assert receipt["blocks"] == total and receipt["violations"] == 0
    assert receipt["source_inequalities"] == 8 * total
    for at in range(0, n, 1024):
        sl = slice(at, at + 1024)
        check(x[..., sl], base[..., sl], y[..., sl])
        if not torch.equal(previous[..., sl], base[..., sl]):
            assert torch.equal(previous[..., sl], y[..., sl])


@pytest.mark.parametrize("main", range(4))
@pytest.mark.parametrize("level", (0., 1.e-7, 1.e-6, 3.e-6, 1.e-5, 3.e-5, .0001, .001, .025))
def test_batched_history(main, level):
    x, b, r = example(4096, main, level)

    def arranged(w):
        return w.unflatten(-1, (4, 1024)).movedim(-2, 0)

    x, b, r = map(arranged, (x, b, r))
    earlier, repaired, failed, recovered = before.comparison(x, b, r)
    result, rejected, saved, attempts = step.comparison(x, b, r)
    assert torch.equal(result["inward"], earlier) and torch.equal(result["repaired"], repaired)
    assert torch.equal(failed, rejected) and torch.equal(recovered, saved)
    frozen = ~rejected | saved
    for mode in step.MODES:
        y = result[mode]
        assert torch.equal(y[frozen], repaired[frozen])
        assert not attempts[mode][frozen].any()
        assert ((attempts[mode] >= 0) & (attempts[mode] <= 8)).all()
        check(x, b, y)


@pytest.mark.parametrize("mode", step.MODES)
def test_exact_integer_energy_of_quiet_components(mode):
    # Every binary32 value is an integer multiple of 2^-149. Compare the
    # two squared distances in integer arithmetic without a slack term.
    def integers(t):
        return [int(math.ldexp(v, 149)) for v in t.flatten().tolist()]

    x, b, r = [t.unflatten(-1, (4, 1024)).movedim(-2, 0) for t in example(4096, 3, 1.e-7)]
    outputs, rejected, saved, attempts = step.comparison(x, b, r)
    result = outputs[mode]
    assert rejected.all() and not saved[1] and b.stride() != result.stride()
    assert torch.equal(outputs["repaired"][1], b[1])
    if mode == "normal":
        assert attempts[mode][1] > 0 and not torch.equal(result[1], b[1])
    for batch in range(4):
        dry = integers(x[batch])
        for stem in range(4):
            initial = integers(b[batch, stem])
            final = integers(result[batch, stem])
            for k in (0, 1):
                increase = sum((v - u) * (u + v - 2*k*d)
                               for u, v, d in zip(initial, final, dry, strict=True))
                assert increase <= 0


def artificial(count):
    x = torch.zeros((3, 2, 1024))
    b = pack(x, torch.full((3, 3, 2, 1024), .125))
    first = b[:, :3].clone()
    first[0:2, 0] += count * (2. ** -26)
    first = pack(x, first)
    original = b.double()
    offsets = (original, original - x[:, None].double())
    radii = tuple(v.square().sum((-1, -2), keepdim=True) for v in offsets)
    return x, b, first, original, offsets, radii


@pytest.mark.parametrize("count", (1, 2, 4, 8))
@pytest.mark.parametrize("mode", step.MODES)
def test_eligible_correction_and_locked_control(count, mode):
    x, b, trial, original, offsets, radii = artificial(count)
    eligible = torch.tensor([True, False, False])
    fixed, at = step._search(x, b, eligible, trial, original, offsets, radii, mode)
    assert 1 <= at[0] <= 8 and not at[1:].any()
    assert torch.equal(fixed[1:], b[1:])
    assert (fixed[0].double() - trial[0].double()).abs().max() <= 2. ** -20
    check(x, b, fixed)


@pytest.mark.parametrize("mode", step.MODES)
def test_reject_large_motion_even_when_the_bound_can_pass(mode):
    x, b, trial, original, offsets, radii = artificial(256)
    fixed, at = step._search(x, b, torch.tensor([True, True, False]), trial, original, offsets, radii, mode)
    assert not at.any() and torch.equal(fixed, b)


@pytest.mark.parametrize("base", (0., .125, -.125, 1000., -1000.))
@pytest.mark.parametrize("sign", (-1., 1.))
def test_one_representable_step(base, sign):
    x = torch.tensor([base], dtype=torch.float32)
    tiny = torch.tensor([sign * 1.e-60], dtype=torch.float64)
    assert torch.equal(step._advance(x, tiny), torch.nextafter(x, torch.tensor([sign * float("inf")])))
    assert torch.equal(step._advance(x, tiny*0.), x)


@pytest.mark.parametrize("sign", (-1., 1.))
def test_overflow_is_not_a_candidate(sign):
    x = torch.tensor([sign * np.finfo("f").max], dtype=torch.float32)
    assert torch.equal(step._advance(x, torch.tensor([sign * 1.e50], dtype=torch.float64)), x)


@pytest.mark.parametrize("modes", ((), ("normal", "normal"), ("repeat", "missing")))
def test_wrong_methods(modes):
    x, b, y = example(128, 3, .01)
    with pytest.raises(ValueError):
        step.comparison(x[None], b[None], y[None], modes=modes)


@pytest.mark.parametrize("name", ("broken", "inf", "nan", "mono", "double"))
def test_invalid_inputs(name):
    x, b, y = example(256, 1, .05)
    if name == "broken":
        y[3, 0, 0] += .02
    elif name == "mono":
        x = x[:1]
    elif name == "double":
        x = x.double()
    else:
        b[0, 0, 0] = float(name)
    with pytest.raises(ValueError):
        step.protect(x, b, y)
