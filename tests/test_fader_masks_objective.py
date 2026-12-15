"""Analytic checks on artificial signals. No optimizer, corpus, or stored parameters."""
import math

import pytest
import torch

from stemgenrt import fader_masks_evaluation as measure
from stemgenrt import fader_masks_objective as loss
from stemgenrt import deck_faders


def batch(seed,size=2048):
    r = torch.Generator().manual_seed(seed)
    truth = torch.randn(4,4,2,size,generator=r)*.04
    dry = truth.sum(1)
    def example():
        x = truth+torch.randn(truth.shape,generator=r)*.01
        x[:,3] = dry-x[:,:3].sum(1)
        return x
    return example(),example(),truth,dry


@pytest.mark.parametrize("seed",range(6))
def test_mixer_penalty_equals_centered_fader_cost(seed):
    g = torch.randn(10,4,dtype=torch.float64,generator=torch.Generator().manual_seed(seed))
    d = g[:,:3]-g[:,3:]
    floor = loss.centered(torch.ones(1,dtype=torch.float64))
    actual = ((d@floor[0])*d).sum(1)/(loss.RIDGE+loss.ABSOLUTE)
    torch.testing.assert_close(actual,(g-g.mean(1,keepdim=True)).square().sum(1))
    torch.testing.assert_close(actual,((1.-g)-(1.-g).mean(1,keepdim=True)).square().sum(1))


@pytest.mark.parametrize("seed",range(4))
@pytest.mark.parametrize("gain",[0.,1.e-5,.03,1.,50.])
def test_whitening_matches_direct_solution(seed,gain):
    release,trial,truth,dry = (v*gain for v in batch(seed))
    _,whiten = loss.targets(release,truth,dry)
    assert whiten.shape==(3,3,3) and whiten.dtype==torch.float64
    q = trial[::2,:3].double()-truth[::2,:3].double()
    energy = loss.relative(q,whiten)
    def signals(x):
        a,b = x[::2,:3].double()-truth[::2,:3].double()
        return a,b,a-b
    x,y = [float(t.double().square().mean()) for t in dry[::2]]
    for j,(old,new,level) in enumerate(zip(signals(release),signals(trial),(x,y,x+y),strict=True)):
        def cov(z):
            return torch.stack([torch.stack([(v*w).mean() for w in z]) for v in z])
        a = cov(old)+(torch.eye(3,dtype=torch.float64)-.25)*(.0003*level+1.e-12)
        ident = torch.eye(3,dtype=torch.float64)
        matrix = torch.linalg.solve_triangular(torch.linalg.cholesky(a),ident,upper=False)
        torch.testing.assert_close(whiten[j],matrix,rtol=1.e-11,atol=1.e-10)
        torch.testing.assert_close(energy[j],matrix@cov(new)@matrix.T)
        eig = torch.linalg.eigvalsh(energy[j])
        for order in (1,4):
            score = loss.penalty(energy,order)[j]
            expected = math.log1p(4.*max(0.,float(eig.pow(order).mean()))**(1/order))
            assert float(score)==pytest.approx(expected,abs=5.e-8)


@pytest.mark.parametrize("seed",range(5))
def test_any_permutation_of_the_physical_faders(seed):
    g = torch.Generator().manual_seed(711+seed)
    z = torch.randn(2,2,4,2,1536,dtype=torch.float64,generator=g)
    z[:,:,3] = -z[:,:,:3].sum(2)
    e = loss.centered(torch.ones(3,dtype=torch.float64))
    def risk(order):
        b,x = z[:,:,list(order[:3])]
        a = loss.gram(torch.cat((b,b[:1]-b[1:])))+e
        return loss.penalty(loss.relative(x,loss.inverse_factor(a)),4)
    baseline = risk([0,1,2,3])
    for _ in range(10):
        torch.testing.assert_close(risk(torch.randperm(4,generator=g).tolist()),baseline)


@pytest.mark.parametrize("arm",loss.model.ARMS)
@pytest.mark.parametrize("mode",["normal","identical","silent","canceled","perfect","only_other"])
def test_stress_and_derivatives(arm,mode):
    reference,pred,truth,dry = batch(212)
    if mode=="identical":
        reference[2] = reference[0]
        truth[2] = truth[0]
        dry[2] = dry[0]
    if mode=="silent":
        reference.zero_()
        truth.zero_()
        dry.zero_()
    if mode=="canceled":
        reference[:,1] = -reference[:,0]
        truth[:,1] = -truth[:,0]
    if mode=="perfect":pred = truth.clone()
    if mode=="only_other":
        truth[:,:3].zero_()
        dry = truth[:,3].clone()
        reference[:,:3].zero_()
    prepared = loss.targets(reference,truth,dry)
    fixed = tuple(v.clone() for v in (reference,truth,dry))
    y = pred.requires_grad_()
    overall,music,guard = loss.objective(y,prepared,arm)
    v = torch.autograd.grad(overall,y)[0]
    assert torch.isfinite(v).all() and torch.isfinite(overall)
    assert (v.abs().sum()>0.)==(mode!="perfect")
    torch.testing.assert_close(overall,.8*music+.2*guard)
    assert all(torch.equal(a,b) for a,b in zip((reference,truth,dry),fixed,strict=True))
    if mode=="perfect":assert overall<1.e-7


@pytest.mark.parametrize("seed",range(3))
def test_mixer_does_not_change_the_control_gradient(seed):
    ref,trial,truth,dry = batch(seed)
    x = trial.requires_grad_()
    prepared = loss.targets(ref,truth,dry)
    values,grads = [],[]
    for arm in loss.model.ARMS:
        overall,music,guard = loss.objective(x,prepared,arm)
        grads.append(torch.autograd.grad(overall,x)[0])
        values.append((overall,music,guard))
    assert torch.equal(grads[0],grads[1])
    assert torch.equal(grads[1][1::2],grads[2][1::2])
    assert not torch.equal(grads[1][::2],grads[2][::2])
    assert values[1][1]>values[2][1] and values[1][2]==values[2][2]


@pytest.mark.parametrize("k",[0.,.1,1.,10.])
def test_repeated_and_split_eigenvalues(k):
    a = torch.eye(3,dtype=torch.float64).unsqueeze(0)*k
    b = torch.diag(torch.tensor([3*k,0.,0.],dtype=torch.float64)).unsqueeze(0)
    torch.testing.assert_close(loss.penalty(a,1),loss.penalty(b,1))
    assert (loss.penalty(b,4)>loss.penalty(a,4)).item()==(k!=0)
    for item in a,b:
        derivative = torch.autograd.grad(loss.penalty(item.requires_grad_(),4).sum(),item)[0]
        assert torch.isfinite(derivative).all()


@pytest.mark.parametrize("order",[1,4])
def test_closed_form_derivative_without_eigenvectors(order):
    g = torch.Generator().manual_seed(465)
    y = torch.randn(2,3,2,5,generator=g,dtype=torch.float64,requires_grad=True)
    w = torch.eye(3,dtype=torch.float64).repeat(3,1,1)
    assert torch.autograd.gradcheck(lambda v:loss.penalty(loss.relative(v,w),order),(y,))


@pytest.mark.parametrize("start",[0,128,1536])
def test_all_seven_direct_remixes(start):
    n = measure.data.SAMPLES+start
    g = torch.Generator().manual_seed(999)
    make = lambda:torch.randn(1,4,2,n,generator=g)
    truth = make()
    outputs = {k:make() for k in measure.metrics.METHODS}
    terms = measure.grouped(outputs,truth,start)
    for span,count in (("whole",n-start),("first",4096)):
        for k,x in outputs.items():
            y = x[...,start:start+count].double()-truth[...,start:start+count].double()
            expected = [y[:,list(v)].sum(1).square().sum() for v in deck_faders.MOVES[3:]]
            assert terms[span][k]==pytest.approx([float(v) for v in expected])


@pytest.mark.parametrize("fault",["truncated","order","type","time","missing","grad","nan","gram"])
def test_measurement_guard(fault,monkeypatch):
    n = measure.data.SAMPLES
    truth = torch.zeros(1,4,2,n)
    outputs = {k:truth.clone() for k in measure.metrics.METHODS}
    start = 0
    if fault=="truncated":truth = truth[...,:-1]
    if fault=="order":outputs = dict(reversed(list(outputs.items())))
    if fault=="type":outputs["joint"] = truth.double()
    if fault=="time":start = -1
    if fault=="missing":del outputs["release"]
    if fault=="grad":outputs["local"].requires_grad_()
    if fault=="nan":outputs["joint"][0,0,0,0]=torch.nan
    if fault=="gram":
        original = deck_faders.error_energies
        def changed(x):
            v,k = original(x)
            k[:,0,0]+=1.
            return v,k
        monkeypatch.setattr(deck_faders,"error_energies",changed)
    with pytest.raises((ValueError,ArithmeticError)):
        measure.grouped(outputs,truth,start)


@pytest.mark.parametrize("fault",["batch","channel","dry","refgrad","targets","arm","dtype","order","release"])
def test_fail_on_invalid_protocol(fault):
    a,x,t,d = batch(34)
    prepared = loss.targets(a,t,d)
    if fault=="batch":a,x,t,d = (v[:2] for v in (a,x,t,d))
    if fault=="channel":t = t[:,:,:1]
    if fault=="dry":d = d[:,:1]
    if fault=="refgrad":a.requires_grad_()
    if fault=="targets":t.requires_grad_()
    if fault=="dtype":x = x.double()
    with pytest.raises(ValueError):
        if fault=="order":loss.penalty(torch.eye(3,dtype=torch.float64)[None],3)
        elif fault=="release":loss.inverse_factor(prepared[1].requires_grad_())
        else:loss.objective(x,loss.targets(a,t,d),"foreign" if fault=="arm" else "joint")
