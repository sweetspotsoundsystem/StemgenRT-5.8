"""Fixed rotations, equal marginals, exact inverse and preservation of the recorded mismatch."""
from collections import Counter
import math

import pytest
import torch

from stemgenrt import stem_blends as mix


def test_all_assignments():
    sequence={arm:[mix.assignment(k,arm) for k in range(1,2241)] for arm in mix.ARMS}
    assert len(set(sequence["separate"]))>100
    for direct,individual in zip(*sequence.values(),strict=True):
        sign,offset,shared=direct
        assert individual[:2]==(sign,offset)
        assert sign in (-1,1) and shared==(offset,)*4
        assert sorted(individual[2])==list(range(4))
    for arm,codes in sequence.items():
        for k in range(4):
            assert Counter((s,v[k]) for s,_,v in codes)==Counter({(s,i):280 for s in (-1,1) for i in range(4)})
            for b in range(0,2240,8):
                assert len({(sign,v[k]) for sign,_,v in codes[b:b+8]})==8


@pytest.mark.parametrize("arm",mix.ARMS)
@pytest.mark.parametrize("step",[1,2,3,4,5,6,7,8,35,140,141,1121,2239,2240])
@pytest.mark.parametrize("dtype",[torch.float32,torch.float64])
def test_orthogonal_source_blend(step,arm,dtype):
    g=torch.Generator().manual_seed(87561)
    y=torch.randn((2,4,2,1024),generator=g,dtype=dtype)
    y[1,2]=0.
    mismatch=torch.randn((2,2,1024),generator=g,dtype=dtype)*.005
    dry=y.sum(1)+mismatch
    remove=dry.clone(),y.clone()
    x,t=mix.blend(dry,y,step,arm)
    c,s=mix.coefficients(step,arm,y)
    sign,offset,slots=mix.assignment(step,arm)
    assert torch.equal(remove[0],dry) and torch.equal(remove[1],y)
    assert x.shape==dry.shape and t.shape==y.shape
    tol=5.e-6 if dtype==torch.float32 else 3.e-14
    def equal(x,z):
        torch.testing.assert_close(x,z,rtol=tol,atol=tol)
    for j,slot in enumerate(slots):
        angle=sign*(2*slot+1)*math.pi/16
        equal(t[0,j],math.cos(angle)*y[0,j]+math.sin(angle)*y[1,j])
        equal(t[1,j],math.cos(angle)*y[1,j]-math.sin(angle)*y[0,j])
    a,b=mismatch
    equal(x-t.sum(1),torch.stack((c[4]*a+s[4]*b,c[4]*b-s[4]*a)))
    equal(mix.rotate(t,c,s,inverse=True),y)
    equal(t.square().sum(0),y.square().sum(0))
    if arm=="shared":
        equal(x,torch.stack((c[4]*dry[0]+s[4]*dry[1],c[4]*dry[1]-s[4]*dry[0])))
    for i in (0,512):
        u,w=mix.blend(dry[...,i:i+512],y[...,i:i+512],step,arm)
        assert torch.equal(u,x[...,i:i+512]) and torch.equal(w,t[...,i:i+512])


@pytest.mark.parametrize("step",[True,False,-1,0,2241,3.,None])
def test_invalid_step(step):
    with pytest.raises(ValueError):
        mix.assignment(step,"shared")


@pytest.mark.parametrize("changed",["arm","grad","shape","dtype","length","samples","channels","count","ref"])
def test_invalid_input(changed):
    x=torch.zeros(2,2,128)
    y=torch.zeros(2,4,2,128)
    arm="shared"
    if changed=="arm":arm="other"
    if changed=="grad":y.requires_grad_()
    if changed=="shape":y=y[:,1:]
    if changed=="dtype":x=x.double()
    if changed=="length":x,y=x[...,:0],y[...,:0]
    if changed=="samples":x,y=x[...,:-1],y[...,:-1]
    if changed=="channels":x,y=x[:,0:1],y[:,:,0:1]
    if changed=="count":x,y=x[:1],y[:1]
    if changed=="ref":x.requires_grad_()
    with pytest.raises(ValueError):
        mix.blend(x,y,2,arm)
