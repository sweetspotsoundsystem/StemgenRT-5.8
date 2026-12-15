"""Numerical tests with constructed inputs. No trainable state or recordings."""
import math
import numpy as np
import pytest
import torch
from stemgenrt import hop_rotation as r


def block(seed, n=1, scale=1., dtype=torch.float32):
    gen=torch.Generator().manual_seed(seed)
    rand=lambda channels: torch.randn((n,channels,2,128),generator=gen,dtype=dtype)*scale
    old=rand(4)
    x=old.sum(1,keepdim=True)
    old=r.reassemble(x,old[:,:3])
    proposal=r.reassemble(x,old[:,:3]+.25*rand(3))
    return x,old,proposal,r.taper().to(dtype)


def dense(x,y,m,w,chord):
    """Build three 256-dimensional rotations without using the vector implementation."""
    x=x.reshape(256)
    y=y.reshape(4,256)
    m=m.reshape(4,256)
    taper=np.tile(w,2)
    P=np.diag(taper)-np.outer(x*taper,x*taper)/np.sum(taper*x*x)
    bases=np.asarray([[.5,.5,-.5,-.5],[1/math.sqrt(2),-1/math.sqrt(2),0.,0.],
                     [0.,0.,1/math.sqrt(2),-1/math.sqrt(2)]])
    changes=bases@(m-y)
    anchor=bases@y
    identity=np.eye(256)
    Q=identity
    for a,b in zip(anchor,changes,strict=True):
        u=P@a
        v=P@b
        power=u@u+1.e-4*(x@x)+1.e-12
        K=(np.outer(v,u)-np.outer(u,v))*(1. if chord else .5)/math.sqrt(power*(power+4.*(v@v)))
        Q=np.linalg.solve(identity-K,(identity+K)@Q)
    np.testing.assert_allclose(Q@Q.T,identity,rtol=1.e-12,atol=2.e-13)
    np.testing.assert_allclose(Q@x,x,rtol=1.e-11,atol=5.e-13)
    return y@(Q.T if not chord else .5*(Q.T+identity))


@pytest.mark.parametrize("seed",range(12))
@pytest.mark.parametrize("chord",[True,False])
def test_dense(seed,chord):
    x,y,m,w=block(seed,dtype=torch.float64)
    got=r.action(y,*r.planes(x,y,m-y,w,chord),chord)
    ref=dense(*[t.numpy() for t in (x,y,m,w)],chord)
    np.testing.assert_allclose(got.numpy().reshape(4,-1),ref,atol=2.e-12,rtol=2.e-12)
    assert not torch.equal(y,got)
    actual=r.transform(x.float(),y.float(),m.float(),w.float(),chord).double()
    np.testing.assert_allclose(actual.numpy().reshape(4,-1),ref,atol=1.6e-6,rtol=1.e-6)


@pytest.mark.parametrize("seed",range(10))
@pytest.mark.parametrize("chord",[True,False])
def test_small_proposal(seed,chord):
    x,y,m,w=block(seed,n=3,dtype=torch.float64)
    deltas=m-y
    def evaluate(amount):
        return r.action(y,*r.planes(x,y,deltas*amount,w,chord),chord)
    scale=1.e-5
    near=(evaluate(scale)-evaluate(-scale))/(2*scale)
    project=lambda z:w*(z-x*r.inner(w*x,z)/r.inner(w*x,x))
    u=project(r.contrasts(y))
    v=project(r.contrasts(deltas))
    v=v/(r.norm(u)+1.e-4*r.norm(x)+1.e-12)
    gradient=torch.zeros_like(y)
    for j in range(3):
        a,b=u[:,j:j+1],v[:,j:j+1]
        gradient+=(b*r.inner(y,a)-a*r.inner(y,b))
    torch.testing.assert_close(near,gradient,atol=1.e-9,rtol=1.e-8)
    assert near.square().sum()>.1
    assert (gradient*deltas).sum()>0.


@pytest.mark.parametrize("seed",range(16))
@pytest.mark.parametrize("chord",[False,True])
@pytest.mark.parametrize("scale",[0.,1.e-15,1.e-6,.01,1.,12.,1.e4])
def test_precision(seed,chord,scale):
    x,y,m,w=block(seed,n=7,scale=scale)
    got=r.transform(x,y,m,w,chord)
    assert torch.equal(got,r.reassemble(x,got[:,:3]))
    assert torch.equal(got[...,::127],y[...,::127])
    assert torch.isfinite(got).all()
    if scale in (0.,1.e-15):assert torch.equal(got,y)
    if scale>=.01:assert not torch.equal(got,y)
    assert torch.equal(y,r.transform(x,y,y,w,chord))
    short=torch.cat([r.transform(a,b,c,w,chord) for a,b,c in zip(*(t.split([1,4,2]) for t in (x,y,m)),strict=True)])
    assert torch.equal(short,got)
    for center in (0.,x):
        previous=r.norm((y-center).double())
        updated=r.norm((got-center).double())
        assert torch.all(updated<=previous*1.00002+1.e-37)
        if not chord:
            assert torch.all(updated>=previous*.99998-1.e-37)
    assert torch.equal(r.transform(-x,-y,-m,w,chord),-got)
    reverse=r.transform(x.flip(-2),y.flip(-2),m.flip(-2),w,chord).flip(-2)
    torch.testing.assert_close(reverse,got,atol=max(1.e-23,1.e-6*scale),rtol=1.e-5)


@pytest.mark.parametrize("seed",range(16))
def test_constant_faders(seed):
    x,y,m,w=block(seed,n=4,dtype=torch.float64)
    g=torch.rand((4,80,4),dtype=torch.float64,generator=torch.Generator().manual_seed(100+seed))
    z=g@y.flatten(2)
    for chord in (False,True):
        a,b=r.planes(x,y,m-y,w,chord)
        q=r.action(y,a,b,False)
        moved=r.action(y,a,b,chord)
        mix=g@moved.flatten(2)
        adjusted=q.flatten(2)
        energy=z.square().sum(-1)
        if chord:energy-=.25*(z-g@adjusted).square().sum(-1)
        torch.testing.assert_close(mix.square().sum(-1),energy,rtol=1.e-12,atol=1.e-12)
        torch.testing.assert_close(q.sum(1,keepdim=True),x,rtol=1.e-12,atol=1.e-12)


@pytest.mark.parametrize("j",range(4))
@pytest.mark.parametrize("chord",[True,False])
def test_silence_and_cancellation(j,chord):
    x,y,m,w=block(103,n=6)
    y[:,j]=0.
    x=y.sum(1,keepdim=True)
    y=r.reassemble(x,y[:,:3])
    where=r.transform(x,y,m,w,chord)
    assert torch.equal(where[:,j],y[:,j])
    y.zero_()
    y[:,j]=x[:,0]
    assert torch.equal(r.transform(x,y,m,w,chord),y)
    y=x*torch.tensor([.3,.7,-.25,.25])[:,None,None]
    y=r.reassemble(x,y[:,:3])
    torch.testing.assert_close(r.transform(x,y,m,w,chord),y,atol=1.e-5,rtol=1.e-5)
    x[:,0]=0.
    assert torch.equal(r.transform(x,r.reassemble(x,y[:,:3]),m,w,chord),r.reassemble(x,y[:,:3]))
    assert torch.all(r.safe(y,r.transform(x,y,m,w,chord)))


@pytest.mark.parametrize("k",range(7))
def test_reject(k):
    x,y,m,w=block(102,n=2)
    args=[x,y,m,w,False]
    args[k%5]=[x[:1],y[:,:3],m[:,:,:1],w[:-1],0,x.double(),y[...,1:]][k]
    with pytest.raises(ValueError):r.transform(*args)


def test_postcheck():
    x,y,m,w=block(132,n=3)
    z=torch.zeros_like(y)
    assert r.safe(z,z).all() and not r.safe(z,z+1.e-25).any()
    assert r.safe(y,y*.95).all() and r.safe(y,y*1.002).all() and not r.safe(y,y*1.01).any()
    assert not r.safe(y,y*float("nan")).any()
    assert r.safe(y,y).all()
