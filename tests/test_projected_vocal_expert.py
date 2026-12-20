import pytest
import torch

from stemgenrt import bounded_residual_vocals as bounds, projected_vocal_expert as expert
from stemgenrt.vocal_projection_gradient import NearestVocal


def waveform(*coordinates):
    result = torch.zeros(1, 2, 128)
    result[0, 0, :len(coordinates)] = torch.tensor(coordinates)
    return result


@pytest.mark.parametrize("coordinates", [(1., .47, .04), (2.2, .1, .03), (-.2, .15, .02), (1., 2.6, .7)])
def test_nearest_geometry_matches_deployment_and_directional_derivative(coordinates):
    m, v = waveform(2.), waveform(1., .5)
    y = waveform(*coordinates).requires_grad_()
    direction, cotangent = waveform(.4, -.3, .8), waveform(.35, .18, -.7)
    value = NearestVocal.apply(m, v, y)
    torch.testing.assert_close(value, bounds.dual_bound_bass.project(m, v, y.detach(), bounds.BOUND_DB), atol=0, rtol=0)
    bounds.bound_ratios(m, v, value)
    derivative, = torch.autograd.grad((value*cotangent).sum(), y)
    eps = .002
    plus, minus = [NearestVocal.apply(m, v, y.detach()+sign*eps*direction) for sign in (1,-1)]
    numeric = ((plus-minus)*cotangent).sum()/(2*eps)
    torch.testing.assert_close((derivative*direction).sum(), numeric, atol=1.2e-4, rtol=3e-4)


def test_partial_last_hop_and_singleton_constraints_have_physical_gradients():
    gen = torch.Generator().manual_seed(104)
    m = torch.randn(3, 2, 145, generator=gen)
    v = m.clone(); v[1].zero_(); m[2].zero_()
    y = torch.randn(m.shape, generator=gen).requires_grad_()
    result = NearestVocal.apply(m, v, y)
    torch.testing.assert_close(result[:2], v[:2], atol=0, rtol=0)
    bounds.bound_ratios(m, v, result)
    grad, = torch.autograd.grad(result.sum(), y)
    assert grad.shape == y.shape and torch.isfinite(grad).all()
    assert torch.count_nonzero(grad[:2]) == 0 and torch.count_nonzero(grad[2]) > 0
    with pytest.raises(ValueError, match="frozen"):
        NearestVocal.apply(m.requires_grad_(), v, y)


def test_reference_loss_uses_ordinary_fader_guard_weights_and_physical_other():
    m = torch.tensor([.3, .6, .8]).reshape(3, 1, 1).expand(-1, 2, 19)
    v, ins = .2*m, .3*m
    residual = m-(ins+v)
    target, other = v+.1, residual-.2
    y = v + torch.tensor([.05, .1, -.1]).reshape(3, 1, 1)
    voice_loss, other_loss = expert.objective(m, ins, v, residual, target, other, y)
    weights = torch.tensor([.4, .3, .3], dtype=torch.float64)
    expected_v = (y.double()-target.double()).square().mean((1,2))/.1**2
    expected_o = ((m-(ins+y)).double()-other.double()).square().mean((1,2))/.2**2
    torch.testing.assert_close(voice_loss, torch.dot(weights, expected_v), atol=5e-7, rtol=5e-7)
    torch.testing.assert_close(other_loss, torch.dot(weights, expected_o), atol=5e-7, rtol=5e-7)
