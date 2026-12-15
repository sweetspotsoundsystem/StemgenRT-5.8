"""Independent stereo delay, normalization, prediction and numerical checks."""
import math

import pytest
import torch

from stemgenrt import source_periods as f


def predict(x,h):
    return f.predict(x,h,f.offsets(),f.reconstruction().to(x.dtype))


def random_inputs(n=2,t=5,seed=4,dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n,4,2,t*128,generator=g,dtype=dtype)
    h = torch.randn(n,4,2,152,generator=g,dtype=dtype)
    return x,h


@pytest.mark.parametrize("lag",range(256,1793,32))
def test_precise_delay_addresses(lag):
    indices = f.offsets().reshape(49,-1)[(lag-256)//32]
    start = (2432-lag)//16
    assert indices.tolist()==list(range(start-40,start,2))+list(range(start-1,start+9))
    assert indices.max()<152 and indices.min()>=0


@pytest.mark.parametrize("sample",range(128))
def test_interpolation_centers(sample):
    column = f.reconstruction()[:,sample]
    times = torch.arange(-1,9)*16+7.5
    assert column.sum()==1. and column.min()>=0.
    assert (column*times).sum()==sample and (column>0).sum()==2


@pytest.mark.parametrize("seed",[15,77,701,72,288,990])
def test_scores_against_independent_scalar_loop(seed):
    x,h = random_inputs(n=1,t=1,seed=seed,dtype=torch.float64)
    forecast,score,_ = predict(x,h)
    for k in range(4):
        grid = h[0,k]
        q = grid[:,112:152:2].flatten()
        scores,curves = [],[]
        for lag in range(16,113,2):
            i = 152-lag
            old = grid[:,i-40:i:2].flatten()
            sim = 2*old.dot(q)/(old.dot(old)+q.dot(q)+40.e-12)
            scores.append(sim)
            curves.append(grid[:,i-1:i+9])
        scores = torch.stack(scores)
        w = (32.*scores).exp()
        w /= w.sum()
        assert score[0,0,k].item()==pytest.approx(max(0.,w.dot(scores).item()),abs=1.e-11)
        centers = torch.einsum("i,icj->cj",w,torch.stack(curves))
        t = torch.arange(128).double()/16.+.53125
        a = t.floor().long()
        ref = centers[:,a]*(1.-(t-a))+centers[:,a+1]*(t-a)
        torch.testing.assert_close(ref,forecast[0,0,k],rtol=1.e-10,atol=1.e-11)


@pytest.mark.parametrize("age",[0,1,2,3,4,5,11,14,18,19,20,21])
@pytest.mark.parametrize("role",range(4))
def test_forecast_does_not_read_current_samples(age,role):
    x,h = random_inputs(t=22,seed=33)
    y,s,tail = predict(x,h)
    u = x.clone()
    u[:,role,:,128*age:]*=-.15
    b,t,later = predict(u,h)
    assert torch.equal(y[:,:age+1],b[:,:age+1])
    assert torch.equal(s[:,:age+1],t[:,:age+1])
    keep = sorted(set(range(4))-{role})
    assert torch.equal(y[:,:,keep],b[:,:,keep]) and torch.equal(s[:,:,keep],t[:,:,keep])
    assert not torch.equal(tail,later)
    assert torch.equal(tail,x[...,-2432:].reshape(2,4,2,152,16).mean(-1))


@pytest.mark.parametrize("freq",[30.,35.,44.,49.,55.,73.4,82.4,98.,110.,146.8,171.,220.])
@pytest.mark.parametrize("harmonics",[False,True])
def test_next_hop_of_sustained_note(freq,harmonics):
    t = torch.arange(64*128,dtype=torch.float64)
    phase = torch.arange(8,dtype=t.dtype).reshape(1,4,2,1)*.291+2.*math.pi*freq*t/44100.
    x = phase.sin()
    if harmonics:
        x += .45*(2.*phase+.4).sin()+.25*(3.*phase-.6).sin()+.12*(5.*phase+.9).sin()
    x = x.float()
    y,s,_ = predict(x,torch.zeros(1,4,2,152))
    a = x.reshape(1,4,2,-1,128).permute(0,3,1,2,4)
    factor,_ = f.restrict(y,s,a,a.sum(2,keepdim=True))
    def err(z):
        return (z[:,19:]-a[:,19:]).square().sum()/a[:,19:].square().sum()
    assert err(y)<.08 and err(y*factor)<.11
    assert not y[:,0].any() and not factor[:,0].any()


@pytest.mark.parametrize("scale",[0.,1.e-7,1.e-4,.03,.65,2.,7.])
@pytest.mark.parametrize("shift",[0.,1.e-7,1.e-4,.1,.5,1.,5.])
@pytest.mark.parametrize("sign",[-1,1])
def test_history_energy_and_error_are_bounded(scale,shift,sign):
    x,h = random_inputs(t=18)
    a = x.reshape(2,4,2,-1,128).permute(0,3,1,2,4)*scale
    y,s,_ = predict(x,h)
    y = (y+.71*a)*sign*shift
    dry = a.sum(2,keepdim=True)
    factor,cues = f.restrict(y,s,a,dry)
    c = y*factor
    assert torch.isfinite(cues).all() and cues.abs().max()<=1.000001
    assert (factor>=0.).all() and (factor<=1.).all()
    def power(z):
        return f.block_power(z.double())
    assert (power(c)<=1.56251*power(a)+1.e-25).all()
    assert (power(a-c)<=1.00001*power(a)+1.e-25).all()
    low = f.current(a,f.reconstruction())
    assert (power(low)<=1.00001*power(a)+1.e-25).all()
    assert not f.restrict(y,s,0.*a,dry)[0].any()
    assert not f.restrict(-a,s,a,dry)[0].any()


@pytest.mark.parametrize("seed",range(21))
def test_stereo_and_polarity(seed):
    x,h = random_inputs(seed=seed)
    a,q,r = predict(x,h)
    b,s,v = predict(-x.flip(2),-h.flip(2))
    torch.testing.assert_close(a,-b.flip(3),atol=2.e-6,rtol=2.e-5)
    torch.testing.assert_close(q,s,atol=1.e-6,rtol=2.e-5)
    assert torch.equal(r,-v.flip(2))


@pytest.mark.parametrize("fault",["batch","width","channels","length","dtype","grad","rank","empty","stems","partial"])
def test_history_rejections(fault):
    x,h = random_inputs()
    if fault=="batch":h=h[:1]
    if fault=="width":h=h[:,:3]
    if fault=="channels":h=h[:,:,:1]
    if fault=="length":h=h[...,:151]
    if fault=="dtype":h=h.double()
    if fault=="grad":h=h.requires_grad_()
    if fault=="rank":x=x[...,None]
    if fault=="empty":x=x[...,:0]
    if fault=="stems":x=x[:,:3]
    if fault=="partial":x=x[...,1:]
    with pytest.raises(ValueError):
        predict(x,h)
