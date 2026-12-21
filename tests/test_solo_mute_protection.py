import numpy as np
import torch
from stemgenrt import solo_mute_protection as safe


def stems(m,x):
    d,b,v=x.float()
    return torch.stack((d,b,v,m-((d+b)+v)))


def bounds(m,a,b):
    for i in range(0,m.shape[-1],1024):
        y=a[...,i:i+1024].double();x=b[...,i:i+1024].double();dry=m[...,i:i+1024].double()
        for center in (torch.zeros_like(dry),dry):
            assert torch.all((y-center).square().sum((-1,-2))<=(x-center).square().sum((-1,-2)))


def test_certified_output_can_retain_a_feasible_improvement():
    t=torch.arange(4096,dtype=torch.float64)*2*np.pi/1024
    m=torch.stack((t.sin(),(2*t).sin())).float();interference=.3*torch.stack(((4*t).cos(),(3*t).cos())).float()
    clean=torch.stack((.4*m,.3*m,.2*m));noise=torch.stack((interference,-interference,.5*interference))
    base=stems(m,clean+noise);better=stems(m,clean+noise*.5)
    z,stats=safe.protect(m,base,better)
    bounds(m,z,base)
    assert stats["changed_blocks"]==stats["blocks"]==4 and stats["source_inequalities"]==32
    assert (z-better).abs().mean()<.02*(base-better).abs().mean()
    torch.testing.assert_close(z[3],m-((z[0]+z[1])+z[2]),atol=0,rtol=0)


def test_partial_blocks_and_silent_or_solo_sources():
    rng=np.random.default_rng(241)
    m=torch.from_numpy(rng.normal(0,.1,(2,3127)).astype(np.float32))
    x=torch.from_numpy(rng.normal(0,.06,(3,2,3127)).astype(np.float32))
    raw=stems(m,x);released=stems(m,x*.6);z,info=safe.protect(m,released,raw)
    bounds(m,z,released)
    assert info["blocks"]==4
    for k in range(4):
        base=torch.zeros_like(released);base[k]=m
        solo,_=safe.protect(m,base,raw)
        torch.testing.assert_close(solo,base,rtol=0,atol=0)
    idem,_=safe.protect(m,released,released)
    torch.testing.assert_close(idem,released,atol=0,rtol=0)
