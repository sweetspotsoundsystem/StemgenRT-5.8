"""Small synthetic operations and derivative tests. No fit or optimizer."""
from collections import Counter

import pytest
import torch

from stemgenrt import stem_blends as mix
from stemgenrt import stem_blends_focus as focus, stem_blends_objective as loss


def inputs(dtype=torch.float64):
    x=torch.randn(2,4,2,256,dtype=dtype,generator=torch.Generator().manual_seed(115))*.08
    return x,x.sum(1)


@pytest.mark.parametrize("arm",mix.ARMS)
@pytest.mark.parametrize("step",[1,2,4,5,6,7,8,141,1121,2240])
def test_zero_error_and_exact_inverse(arm,step):
    y,x=inputs()
    _,z=mix.blend(x,y,step,arm)
    assert loss.objective(y,z,y,z,x,step,arm)==0.
    first=y*.75
    other=z*.75
    direct,consistency=loss.terms(first,other,y,z,x,step,arm)
    assert direct>0. and 0.<=consistency<1.e-24
    faulty=z.clone()
    faulty[:,0]+=.1
    direct,consistency=loss.terms(y,faulty,y,z,x,step,arm)
    torch.testing.assert_close(direct,consistency)
    assert direct>0.


@pytest.mark.parametrize("arm",mix.ARMS)
@pytest.mark.parametrize("step",[1,5,1120])
def test_derivatives(arm,step):
    y,x=inputs()
    _,target=mix.blend(x,y,step,arm)
    a,b=y[...,:2],target[...,:2]
    ordinary=(a*.85).clone().requires_grad_()
    predicted=(b*.72).clone().requires_grad_()
    def f(u,v):
        return loss.objective(u,v,a,b,x[...,:2],step,arm)
    assert torch.autograd.gradcheck(f,(ordinary,predicted),fast_mode=True)
    grads=torch.autograd.grad(f(ordinary,predicted),(ordinary,predicted))
    assert all(g.isfinite().all() and torch.count_nonzero(g) for g in grads)


@pytest.mark.parametrize("k",range(5))
def test_fixed_inputs_only(k):
    y,x=inputs()
    args=[y.clone(),y.clone(),y.clone(),y.clone(),x.clone()]
    args[k]=args[k].float()
    with pytest.raises(ValueError):
        loss.terms(*args,2,"shared")


def test_protect_held_labels():
    y,x=inputs()
    for k in range(2,5):
        args=[y,y,y.clone(),y.clone(),x.clone()]
        args[k].requires_grad_()
        with pytest.raises(ValueError):
            loss.terms(*args,1,"shared")


def test_balance_exposures():
    labels=Counter(focus.assignment(step) for step in range(1,2241))
    assert labels==Counter({(j,level):280 for j in range(4) for level in (0.,10**(-24./20.))})


@pytest.mark.parametrize("step",range(1,17))
@pytest.mark.parametrize("louder",[0,1])
def test_pre_roll_is_transformed_but_does_not_set_the_level(step,louder):
    y,_=inputs()
    role,level=focus.assignment(step)
    y[louder,role,...,128:]*=20
    y[1-louder,role,...,:128]*=400
    x=y.sum(1)+.003
    stereo,target,chosen=focus.example(x,y,step,128)
    assert chosen.item()==louder
    assert stereo.shape==(1,2,256) and target.shape==(1,4,2,256)
    for k in range(4):
        torch.testing.assert_close(target[0,k],y[louder,k]*(1 if k==role else level))
    torch.testing.assert_close(stereo,target.sum(1)+.003*level)
    assert focus.objective(target,target,role)==0.
    noisy=(target+.01).requires_grad_()
    score=focus.objective(noisy,target,role)
    assert 0.<score<100.
    g,=torch.autograd.grad(score,noisy)
    assert g.isfinite().all() and torch.all(g[:,role]>0.)
    assert g[:,role].mean()>g[:,(role+1)%4].mean()


@pytest.mark.parametrize("step",[1,5,2240])
def test_empty_tied_target(step):
    y,x=inputs()
    role,_=focus.assignment(step)
    y[:,role]=0.
    z,t,i=focus.example(x,y,step,128)
    assert i.item()==0 and torch.isfinite(z).all()
    pred=torch.ones_like(t,requires_grad=True)
    v=focus.objective(pred,t,role)
    assert v==0. and not torch.count_nonzero(torch.autograd.grad(v,pred)[0])


@pytest.mark.parametrize("bad",[-1,2241,0,1.0,False,None])
def test_exposure_step(bad):
    with pytest.raises(ValueError):
        focus.assignment(bad)


@pytest.mark.parametrize("bad",[-128,256,512,False,1,64,0.0,None])
def test_exposure_pre_roll(bad):
    y,x=inputs()
    with pytest.raises(ValueError):
        focus.example(x,y,1,bad)


@pytest.mark.parametrize("bad",[-1,4,1.0,False,None])
def test_focus_label(bad):
    y,_=inputs()
    with pytest.raises(ValueError):
        focus.objective(y[:1],y[:1],bad)


@pytest.mark.parametrize("arm",mix.ARMS)
def test_zero_waveform_gradients(arm):
    truth=torch.zeros(2,4,2,256)
    x=truth.sum(1)
    pred=truth.clone().requires_grad_()
    value=loss.objective(pred,pred,truth,truth,x,1,arm)
    assert value==0. and torch.equal(torch.autograd.grad(value,pred)[0],truth)
