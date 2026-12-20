import pytest
import torch

from stemgenrt import dual_domain_vocal_guard as study


@pytest.mark.parametrize(("raw","normals","expected"),[
    ((-1.,-2.,3.),((1.,0.,0.),(0.,1.,0.)),(-1.,-2.,3.)),
    ((2.,-1.,3.),((1.,0.,0.),(0.,1.,0.)),(0.,-1.,3.)),
    ((2.,1.,3.),((1.,0.,0.),(0.,1.,0.)),(0.,0.,3.)),
    ((2.,1.,3.),((1.,0.,0.),(2.,0.,0.)),(0.,1.,3.)),
    ((-2.,1.,3.),((1.,0.,0.),(-1.,0.,0.)),(0.,1.,3.)),
    ((2.,1.,3.),((0.,0.,0.),(0.,1.,0.)),(2.,0.,3.)),
    ((1.,1.,3.),((1.,0.,0.),(-1.,1.,0.)),(0.,0.,3.)),
])
def test_smallest_change_satisfies_both_vocal_gradient_halfspaces(raw,normals,expected):
    step=torch.tensor(raw,dtype=torch.float64)
    gradients=torch.stack([study.normalize(torch.tensor(g,dtype=torch.float64)) for g in normals])
    result,_=study.closest_step(step,gradients)
    torch.testing.assert_close(result,torch.tensor(expected,dtype=torch.float64),rtol=0,atol=1e-12)
    assert (gradients@result).max()<=1e-12


def test_displacement_requires_double_precision_inputs():
    with pytest.raises(ValueError,match="double"):
        study.closest_step(torch.ones(3),torch.ones(2,3))


def test_two_natural_domains_start_with_independent_empty_vocal_histories():
    mixture = torch.stack((torch.ones(2, 384), torch.full((2, 384), 2.)))
    voice = torch.stack((mixture[0] * .25, mixture[1] * .75))
    fraction, history = study.shrink.activity(mixture, voice)
    for idx in range(2):
        empty = torch.zeros((1, 2, study.shrink.WINDOW - 1), dtype=torch.float64)
        separate, tail = study.shrink.activity(mixture[idx:idx+1], voice[idx:idx+1], empty)
        torch.testing.assert_close(fraction[idx], separate[0], rtol=0, atol=0)
        torch.testing.assert_close(history[idx], tail[0], rtol=0, atol=0)
