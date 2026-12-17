"""Synthetic checks for the correction segment and its detached regression target."""
import math

import pytest
import torch

from stemgenrt import correction_advantage as gain


def allowed(ratio):
    share = min(ratio**2,(ratio-1.)**2,1.-ratio**2,1.-(ratio-1.)**2)
    u = min(1.,max(0.,(64.*share-1.)/7.))
    return (3.-2.*u)*u**2


@pytest.mark.parametrize("ratio",[-1.,0.,.1,.125,.2,.25,.375,.5,.75,.875,.95,1.,1.5,2.])
@pytest.mark.parametrize("scale",[1.e-6,.02,30.])
def test_distance_to_both_endpoints(ratio,scale):
    x = torch.full((1,1,1,2,512),scale,dtype=torch.float64)
    energy = gain.balls.energies(ratio*x,x)
    for distances in (energy,energy.flip(-1)):
        actual = gain.evidence(distances,gain.power(x))
        assert actual.item()==pytest.approx(allowed(ratio),abs=1.e-10)


@pytest.mark.parametrize("arm",gain.ARMS)
@pytest.mark.parametrize("scale",[0.,1.e-6,.002,.2,2.])
@pytest.mark.parametrize("ratio",[0.,.1,.25,.4,.6,.82,1.,1.5])
def test_taper_and_margin(arm,scale,ratio):
    x = torch.randn((2,2,7*512),generator=torch.Generator().manual_seed(777))*scale
    p = (x[:,None]*ratio).expand(-1,3,-1,-1)
    q = x[:,None]+torch.roll(p,65,-1)*.8
    t,w = gain.taper(),torch.zeros(2,7,128,24)
    head = gain.head().eval().requires_grad_(False)
    assert torch.equal(gain.limit(x,p,p,t,w,head,arm,False)[0],p)
    y,extra = gain.limit(x,p,q,t,w,head,arm,False)
    assert extra is None and torch.isfinite(y).all()
    trial,messages = gain.limit(x,p,q,t,w,head,arm,True)
    assert torch.equal(trial,y)
    assert messages.shape==(2,3,7,2050)
    low,direction,dry,logit = messages.split([1024,1024,1,1],-1)
    strict = gain.fixed.protect(x,p,q,t,True)
    assert torch.equal(low,gain.blocks(strict).flatten(-2))
    assert not logit.count_nonzero()
    share = allowed(ratio)
    if not share or arm=="local":
        assert torch.equal(y,strict)
    if not share:
        assert not direction.count_nonzero()
    fraction = 0. if arm=="local" else .5
    torch.testing.assert_close(gain.blocks(y).flatten(-2),low+fraction*direction)

    def energy(signal):
        return signal.double().unflatten(-1,(-1,512)).square().sum((2,4))

    torch.testing.assert_close(dry[...,0].double(),energy(x[:,None]).expand(-1,3,-1),atol=1.e-19,rtol=4.e-7)
    radius = 1.+.4*fraction*share
    tol = 10.**(.0051/10.)
    assert torch.all(energy(y)<=tol*radius**2*energy(p))
    assert torch.all(energy(y.double()-x[:,None])<=tol*radius**2*energy(p.double()-x[:,None]))
    for j in [0,511]:
        assert torch.equal(y[...,j::512],p[...,j::512])


@pytest.mark.parametrize("logit",[-40.,-2.,0.,2.,40.])
@pytest.mark.parametrize("requested",[-2.,0.,.25,1.,1.5])
@pytest.mark.parametrize("change",[0.,1.e-5,.25])
def test_optimum_with_orthogonal_error(logit,requested,change):
    state = torch.zeros(2,3,5,2050)
    state[...,14] = .2
    state[...,1024+14] = change
    state[...,2048] = 2.
    state[...,2049] = logit
    truth = torch.zeros(2,4,2,5*512)
    truth[:,:3,0,14::512] = .2+requested*change
    truth[:,:3,1] = 5.
    truth[:,3] = -2.
    weight = change**2/(change**2+2.e-5)
    score = 1./(1.+math.exp(-logit))
    expected = weight*(score-min(1.,max(0.,requested)))**2
    actual = gain.hindsight(state,truth)
    assert float(actual)==pytest.approx(expected,abs=2.e-7)


@pytest.mark.parametrize("source",[0,1,2])
@pytest.mark.parametrize("ratio",[.1,.2,.5,.9])
def test_one_decision_for_both_channels(source,ratio):
    dry = torch.ones(1,2,512)
    p = (ratio*dry[:,None]).expand(-1,3,-1,-1)
    raw = 6.*p
    head = gain.head().eval().requires_grad_(False)
    head[-1].bias.fill_(-40.)
    head[-1].bias[source] = 40.
    y,m = gain.limit(dry,p,raw,gain.taper(),torch.zeros(1,1,128,24),head,"joint",True)
    low,direction,_,__ = m.split([1024,1024,1,1],-1)
    expected = low.clone()
    expected[:,source] += direction[:,source]
    torch.testing.assert_close(gain.blocks(y).flatten(-2),expected)
    norm = direction[:,source].square().sum().sqrt().item()
    assert norm==pytest.approx(.4*allowed(ratio)*32.*min(ratio,1.-ratio),abs=1.e-5)
    assert torch.equal(y[:,:,0],y[:,:,1])


@pytest.mark.parametrize("error",["batch","source","stereo","tail","type","count","width","empty"])
def test_reject_misaligned_targets(error):
    state = torch.zeros(2,3,5,2050)
    truth = torch.zeros(2,4,2,5*512)
    if error=="batch":truth = truth[:1]
    if error=="source":truth = truth[:,:3]
    if error=="stereo":truth = truth[:,:,:1]
    if error=="tail":truth = truth[...,:-1]
    if error=="type":truth = truth.double()
    if error=="count":state = state[:,:2]
    if error=="width":state = state[...,:-1]
    if error=="empty":state,truth = state[:0],truth[:0]
    with pytest.raises(ValueError):
        gain.hindsight(state,truth)


@pytest.mark.parametrize("error",["length","context","head","arm","type","flag"])
def test_reject_wrong_decision_inputs(error):
    dry = torch.ones(1,2,512)
    p = torch.ones(1,3,2,512)
    w = torch.zeros(1,1,128,24)
    head,arm,training = gain.head(),"joint",False
    if error=="length":dry = dry[...,:-1]
    if error=="context":w = w.repeat(1,2,1,1)
    if error=="head":head = None
    if error=="arm":arm = "learn"
    if error=="type":w = w.double()
    if error=="flag":training = 1
    with pytest.raises(ValueError):
        gain.limit(dry,p,p,gain.taper(),w,head,arm,training)
