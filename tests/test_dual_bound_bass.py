import numpy as np
import pytest
import torch

from stemgenrt import dual_bound_bass as dual


def vector(x,y):
    return torch.tensor([[[x],[y]]],dtype=torch.float32)


def test_intersection_of_two_stereo_balls_at_their_surface_and_axis():
    m,b = vector(2,0),vector(1,1)
    for src,expected in ((vector(1,3),b),(vector(1,-3),vector(1,-1)),(vector(1.8,0),vector(np.sqrt(2),0)),
                         (vector(0,0),vector(2-np.sqrt(2),0)),(vector(1,.1),vector(1,.1))):
        torch.testing.assert_close(dual.project(m,b,src,0.),expected,rtol=0,atol=3e-7)
    torch.testing.assert_close(dual.project(vector(0,0),b,vector(3,4),0.),vector(.6*np.sqrt(2),.8*np.sqrt(2)),rtol=0,atol=3e-7)
    assert torch.equal(dual.project(m,vector(1,0),vector(1,9),0.),vector(1,0))


@pytest.mark.parametrize("arm", ["strict","relaxed"])
def test_both_float32_error_bounds_and_partial_physical_hops(arm):
    gen=torch.Generator().manual_seed(701)
    mix,base,y=(torch.randn(3,2,265,generator=gen) for _ in range(3))
    base[0]=mix[0]+.0003*base[0]
    base[1]*=.0002
    db=dual.RADII_DB[arm]
    out=dual.project(mix,base,y,db)
    assert torch.equal(dual.project(mix,base,base,db),base)
    for start in range(0,265,128):
        sl=slice(start,start+128)
        assert torch.equal(out[...,sl],dual.project(mix[...,sl],base[...,sl],y[...,sl],db))
        for center in (mix[...,sl].double(),torch.zeros_like(mix[...,sl].double())):
            after=(out[...,sl].double()-center).square().sum((1,2))
            budget=10**(db/10)*(base[...,sl].double()-center).square().sum((1,2))
            assert torch.all(after<=budget+2e-13)
