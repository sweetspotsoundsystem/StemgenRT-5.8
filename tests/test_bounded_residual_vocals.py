import pytest
import torch

from stemgenrt import bounded_residual_vocals as model
from stemgenrt.bounded_residual_vocal_training import select


def test_both_vocal_limits_hold_on_quiet_collinear_and_partial_hops():
    rng=torch.Generator().manual_seed(734)
    m=torch.randn(7,2,128*5+17,generator=rng)*.1
    v=.2*m+.1*torch.randn(m.shape,generator=rng)
    delta=torch.randn(m.shape,generator=rng)*.7
    v[0]=0;v[1]=m[1];m[2]=0;v[3]=.3*m[3];v[4]=m[4]*(1-1e-6)
    m[5]*=1e-14;v[5]*=1e-14;delta[6]=0
    for arm in model.ARMS:
        for strength in model.STRENGTHS:
            out=model.project(m,v,delta,arm,strength)
            assert torch.isfinite(out).all() and out.shape==m.shape
            torch.testing.assert_close(out[0],v[0],rtol=0,atol=0)
            torch.testing.assert_close(out[1],v[1],rtol=0,atol=0)
            joined=[]
            for at in range(0,m.shape[-1],128):
                sl=slice(at,at+128)
                g=model.project(m[...,sl],v[...,sl],delta[...,sl],arm,strength)
                joined.append(g)
                for target in (torch.zeros_like(g),m[...,sl]):
                    before=(v[...,sl].double()-target).square().sum((1,2))
                    after=(g.double()-target).square().sum((1,2))
                    assert torch.all(after<=model.FACTOR*before)
            torch.testing.assert_close(out,torch.cat(joined,-1),atol=3e-8,rtol=1e-6)
    with pytest.raises(RuntimeError,match="CUDA"):
        select([],"nearest_waveform","cpu")


def test_ray_follows_direction_and_nearest_projection_retains_a_feasible_proposal():
    generator=torch.Generator().manual_seed(74)
    m=torch.randn(1,2,128,generator=generator)
    x=torch.randn(m.shape,generator=generator)
    v=.3*m+.3*x
    delta=-.025*x
    for a in model.ARMS:
        out=model.project(m,v,delta,a,1.)
        assert torch.equal(out,v+delta)
    large=3*torch.randn(m.shape,generator=generator)
    ray=model.project(m,v,large,"along_correction",1.)
    nearest=model.project(m,v,large,"nearest_waveform",1.)
    step=ray.double()-v;direction=large.double();ratio=(step*direction).sum()/direction.square().sum()
    assert 0<ratio<1
    torch.testing.assert_close(step,ratio*direction,rtol=1e-4,atol=2e-7)
    assert (nearest-v-large).square().sum()<=(ray-v-large).square().sum()
