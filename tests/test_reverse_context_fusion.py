import numpy as np
import pytest
import torch

from stemgenrt import reverse_context_fusion as fusion,reverse_context_fusion_training as train


def separator(w):
    d=w*np.float32(.5);b=np.zeros_like(w);v=np.roll(w,1,axis=1)*np.float32(.2)
    return np.stack((d,b,v,w-((d+b)+v)))


@pytest.mark.parametrize("length",[99,33123])
def test_four_pass_alignment_and_portable_band_boundaries(length):
    rng=np.random.default_rng(1937);w=rng.normal(0,.1,(2,length)).astype(np.float32)
    calls=[]
    def render(x):
        calls.append(x.copy());return separator(x)
    base,fourth=fusion.passes(w,render)
    assert [len(x.T) for x in calls]==[length,length+43,length+85,length+64,length]
    np.testing.assert_array_equal(calls[-1],w[:,::-1])
    theta=np.linspace(0,.5,9).reshape(3,3)
    for arm in fusion.ARMS:
        z=fusion.blend(w,base,fourth[arm],theta)
        bands=train.bands(torch.from_numpy(base),torch.from_numpy(fourth[arm]),0,length)
        actual=train.estimate(torch.from_numpy(w),torch.from_numpy(base),bands,torch.from_numpy(theta),0,length)
        np.testing.assert_allclose(z,actual.numpy(),rtol=1e-6,atol=1e-7)
        np.testing.assert_array_equal(z[3],w-((z[0]+z[1])+z[2]))
        np.testing.assert_array_equal(fusion.blend(w,base,fourth[arm],np.zeros((3,3))),base)


def test_bands_sum_and_fit_is_gpu_only():
    delta=np.random.default_rng(33).normal(size=(3,2,1209))
    np.testing.assert_allclose(fusion.split(delta).sum(-1),delta,rtol=1e-13,atol=3e-15)
    with pytest.raises(RuntimeError,match="CUDA"):
        train.equations(torch.zeros(3),None,None,None)
    with pytest.raises(RuntimeError,match="CUDA"):
        train.solve(torch.eye(9),torch.ones(9))
