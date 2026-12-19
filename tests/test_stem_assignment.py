"""Numerical checks on fixed tensors. No fitting, parameter updates or datasets."""
import itertools
import math

import numpy as np
import pytest
import torch

from stemgenrt import stem_assignment as loss


def music(n=4096, dtype=torch.double):
    gen = torch.Generator().manual_seed(45810)
    return torch.randn((2, 4, 2, n), generator=gen, dtype=dtype)


@pytest.mark.parametrize("n", loss.SCALES)
@pytest.mark.parametrize("dtype", (torch.float, torch.double))
@pytest.mark.parametrize("length", (1, 2, 3))
@pytest.mark.parametrize("mode", ("noise", "edges", "dc", "nyquist"))
def test_energy_and_frame_order(n, dtype, length, mode):
    t = music(n*length, dtype)
    if mode == "edges":
        t[..., 1:-1] = 0.
    if mode == "dc":
        t.fill_(1.)
    if mode == "nyquist":
        t.fill_(1.)
        t[..., 1::2] = -1.
    z = loss.analysis(t, n)
    assert z.shape == (*t.shape[:-1], length*4+3, n//2+1)
    assert torch.isfinite(z).all()
    torch.testing.assert_close(z.abs().square().sum((-2, -1)), t.square().sum(-1),
                               rtol=2.e-6 if dtype == torch.float else 2.e-13, atol=2.e-12)
    if dtype == torch.double:
        # Independent reference with chronological frames and a NumPy FFT.
        x = np.pad(t[0, 1, 0].numpy(), (3*n//4, 3*n//4))
        windows = np.lib.stride_tricks.sliding_window_view(x, n)[::n//4]
        w = np.sqrt(.5) * np.sin(np.pi*(np.arange(n)+.5)/n)
        expected = np.fft.rfft(windows*w, norm="ortho")
        expected[:, 1:-1] *= math.sqrt(2.)
        grouped = np.concatenate([expected[i::4] for i in range(4)])
        np.testing.assert_allclose(z[0, 1, 0].numpy(), grouped, rtol=2.e-12, atol=2.e-13)


def complex_example(dtype=torch.cdouble):
    # Four active sources at four distinct frequencies, plus an empty cell.
    t = torch.zeros(1, 4, 2, 1, 5, dtype=dtype)
    for i in range(4):
        t[0, i, 0, 0, i] = .75 - .5j
        t[0, i, 1, 0, i] = .25 + 1.j
    return t


@pytest.mark.parametrize("dtype", (torch.cfloat, torch.cdouble))
def test_labels_and_cold_output(dtype):
    t = complex_example(dtype)
    direction, teacher, weight = loss.targets(t)
    score = 4. / (1. + loss.NOISE_FLOOR*4./5.)
    a = torch.eye(4, dtype=t.real.dtype)[None, :, None, :] * score
    torch.testing.assert_close(teacher[..., :4], a)
    torch.testing.assert_close(weight[0, 0, :4], weight.new_full((4,), 1./1.04))
    assert not weight[..., -1].any() and not direction[..., -1].any()
    assert not teacher.requires_grad and weight.sum() < 4.
    empty = torch.zeros_like(t, requires_grad=True)
    value = loss.compare(empty, t)
    d, = torch.autograd.grad(value, (empty,))
    assert torch.isfinite(d).all() and not d[..., -1].any()
    for k in range(4):
        deriv = (d*t[:, k:k+1].conj()).real.sum((0, 2, 3, 4))
        assert deriv[k] < 0 and all(deriv[i] > 0 for i in range(4) if i != k)
    # A uniform posterior compared with the elementary four-way teacher.
    lead = math.exp(score)/(math.exp(score)+3.)
    other = 1./(math.exp(score)+3.)
    expected = (lead*math.log(lead*4.) + 3.*other*math.log(other*4.))/1.04
    assert value.item() == pytest.approx(expected, rel=3.e-6)


@pytest.mark.parametrize("perm", itertools.permutations(range(4)))
def test_role_invariance_and_cost_of_swap(perm):
    t = complex_example()
    y = t[:, perm].clone()
    value = loss.compare(y, t)
    if perm == tuple(range(4)):
        assert value == 0.
    else:
        assert value > .1
    torch.testing.assert_close(loss.compare(y[:, perm], t[:, perm]), value)
    torch.testing.assert_close(loss.compare(y.flip(2), t.flip(2)), value)
    torch.testing.assert_close(loss.compare(-y, -t), value)
    torch.testing.assert_close(loss.compare(y*1.j, t*1.j), value)


@pytest.mark.parametrize("dtype", (torch.cfloat, torch.cdouble))
def test_phase_and_common_shift(dtype):
    t = complex_example(dtype)
    # Orthogonal complex components remain supervised by the waveform loss.
    assert loss.compare(t*1.j, t) > 0.
    assert loss.compare(-t, t) > loss.compare(t*1.j, t)
    assert loss.compare(0.*t, t) < loss.compare(-t, t)
    y = .2*t.roll(2, 1)
    torch.testing.assert_close(loss.compare(y, t), loss.compare(y+t.sum(1, keepdim=True), t))
    torch.testing.assert_close(loss.compare(4.*y, 4.*t), loss.compare(y, t))


@pytest.mark.parametrize("share", (0., .1, .35, .49, .50, .51, .75, .85, .9, .95, 1.))
def test_majority_ramp(share):
    t = complex_example()
    t[..., 0] = 0.
    # Split the remaining power equally including at a half-power tie.
    t[:, 0, 0, 0, 0] = math.sqrt(share)
    t[:, 1:, 0, 0, 0] = math.sqrt((1. - share)/3.)
    _, _, mass = loss.targets(t)
    if share <= .5:
        assert mass[0, 0, 0] < 1.e-12
    else:
        w = share * min(1., (share - .5) / .4)
        scale = .01 * t.abs().square().sum()
        assert mass[0, 0, 0] == pytest.approx(float(w/(w + scale)), rel=1.e-11)


def test_weak_source_gate():
    t = complex_example()
    t[:, 2] = 0.
    assert loss.compare(t.roll(1, 1), t) == 0.
    v = []
    for level in (.01, .02, .04, .08):
        t[:, 2] = level * complex_example()[:, 2]
        v.append(loss.targets(t)[2][0, 0, 0].item())
    assert 0. < v[0] < v[1] < v[2] < v[3] < 1.


def test_exact_tie_and_complete_silence():
    for t in [complex_example()*0., complex_example().sum(1, keepdim=True).expand(-1, 4, -1, -1, -1)]:
        y = complex_example().requires_grad_()
        z = loss.compare(y, t)
        g, = torch.autograd.grad(z, y)
        assert z.item() == 0. and torch.count_nonzero(g) == 0


@pytest.mark.parametrize("dtype", (torch.float, torch.double))
@pytest.mark.parametrize("n", (4096, 8192))
def test_complete_objective(dtype, n):
    t = music(n, dtype)
    y = (.65*t + .35*t.roll(1, 1)).requires_grad_()
    value = loss.objective(y, t)
    assert value > 0.
    g, = torch.autograd.grad(value, y)
    assert torch.isfinite(g).all() and g.norm() > 0.
    assert not t.requires_grad and t.grad is None
    torch.testing.assert_close(value, loss.objective(y[:1], t[:1])*.5+loss.objective(y[1:], t[1:])*.5)
    torch.testing.assert_close(g.sum(1), torch.zeros_like(g[:, 0]), rtol=0., atol=2.e-10)
    assert loss.objective(t, t) == 0.
    if dtype == torch.double:
        v = music(n, dtype).roll(2, 1)
        eps = 1.e-5
        fd = (loss.objective(y.detach()+eps*v, t)-loss.objective(y.detach()-eps*v, t))/(2.*eps)
        torch.testing.assert_close((g*v).sum(), fd, rtol=3.e-6, atol=1.e-9)


@pytest.mark.parametrize("n", (True, 17, 1024., -1, 8192, None))
def test_wrong_scales(n):
    with pytest.raises(ValueError):
        loss.analysis(music(), n)


@pytest.mark.parametrize("issue", ("grad", "dtype", "count", "short", "shape", "channels", "fraction", "empty", "device"))
def test_invalid_batch(issue):
    t = music()
    y = t.clone()
    if issue == "grad":t.requires_grad_()
    if issue == "dtype":t = t.float()
    if issue == "count":t = y = t[:, :3]
    if issue == "short":t = y = t[..., :1024]
    if issue == "shape":t = t[:1]
    if issue == "channels":t = y = t[:, :, :1]
    if issue == "fraction":t = y = t[..., :-1]
    if issue == "empty":t = y = t[:0]
    if issue == "device":t = t.to("meta")
    with pytest.raises(ValueError):
        loss.objective(y, t)


@pytest.mark.parametrize("issue", ("grad", "dtype", "shape", "zero", "count", "length"))
def test_invalid_spectra(issue):
    z = complex_example()
    y = z.clone()
    if issue == "grad":z.requires_grad_()
    if issue == "dtype":z = y = z.real
    if issue == "shape":z = z[..., :-1]
    if issue == "zero":z = y = z[..., :0]
    if issue == "count":z = y = z[:, :3]
    if issue == "length":y = y[..., :-2]
    with pytest.raises(ValueError):
        loss.compare(y, z)
