"""Synthetic checks of the loss and exact four-gain solution. No optimizer steps."""
import math

import pytest
import torch

from stemgenrt import fader_tail_objective as loss
from stemgenrt import huber_remix_training as train
from stemgenrt import moving_fader_objective as previous


@pytest.mark.parametrize("excess",[0.,.0001,.00099,.001,.00101,.002,.0035,.005999,.006,.0061,.01,.04,.20,2.])
@pytest.mark.parametrize("count",[1,2,7])
def test_response_and_derivative(excess,count):
    increase = torch.full((count,),excess,dtype=torch.float64,requires_grad=True)
    result = loss.penalty(increase)
    d = min(1.,max(0.,(excess-.001)/.005))
    value = .03*d**2+12.*max(0.,excess-.006)
    torch.testing.assert_close(result,torch.full_like(increase,value),atol=1.e-13,rtol=1.e-12)
    grad, = torch.autograd.grad(result.sum(),increase)
    torch.testing.assert_close(grad,torch.full_like(increase,12.*d),atol=1.e-13,rtol=1.e-12)
    if excess>=.01:
        old = .12*excess/(.01**2+excess**2)
        assert grad.min()>=2.*old


@pytest.mark.parametrize("q",[torch.ones(2),torch.ones(2,2).double(),torch.zeros(0).double()])
def test_vector_of_double_precision_errors(q):
    with pytest.raises(ValueError):
        loss.penalty(q)


@pytest.mark.parametrize("source",range(3))
@pytest.mark.parametrize("offset",[0,1,4,7])
@pytest.mark.parametrize("amount",[0.,.0005,.001,.002,.006,.02,.125])
@pytest.mark.parametrize("gain",[.125,1.])
def test_independent_fader_maxima_and_dry_normalization(source,offset,amount,gain):
    samples = 2048
    truth = torch.zeros(4,4,2,samples)
    truth[:,3] = gain
    dry = truth.sum(1)
    old,y = truth.clone(),truth.clone()
    # Equal amounts are lost and gained in nonoverlapping intervals. Only one
    # of the two ordinary examples contributes. Controls deliberately differ.
    for part,out in ((offset,y),((offset+1)%8,old)):
        block = slice(part*256,(part+1)*256)
        out[0,source,:,block] = gain*math.sqrt(amount*8.)
        out[0,3,:,block] -= out[0,source,:,block]
    y[1::2,source] = 3.*gain
    y[1::2,3] = -2.*gain
    prepared = train.targets(old,truth,dry)
    stats = prepared[1]
    continuous = previous.overrun(y[::2],truth[::2],stats,"joint")
    assert continuous.tolist()==pytest.approx([amount,0.],abs=1.e-7)
    assert previous.overrun(y[::2],truth[::2],stats,"static").count_nonzero()==0
    fixed = train.objective(y,prepared,"local")
    huber = train.objective(y,prepared,"joint")
    log = train.objective(y,prepared,"log")
    for got,arm in ((fixed,"local"),(log,"joint")):
        exact = previous.objective(y,prepared,arm)
        assert all(torch.equal(x,z) for x,z in zip(got,exact,strict=True))
    for actual,expected in ((huber,loss.penalty(continuous).mean()),
                            (log,.03*torch.log1p((continuous[0]/.01).square()))):
        assert torch.equal(actual[2],fixed[2])
        torch.testing.assert_close(actual[0],fixed[0]+.8*expected.float())
        torch.testing.assert_close(actual[1],fixed[1]+expected.float())


@pytest.mark.parametrize("scale",[0.,1.e-7,.001,.3,1.])
@pytest.mark.parametrize("arm",loss.ARMS)
def test_preserve_intervention_term_and_gradients(scale,arm):
    g = torch.Generator().manual_seed(7801)
    truth,delta,other = torch.randn(3,4,4,2,2048,generator=g)*scale
    dry = truth.sum(1)
    old,y = truth+.1*delta,(truth+other).requires_grad_()
    prepared = train.targets(old,truth,dry)
    fixed = train.objective(old,prepared,arm)
    original = previous.base.objective(old,prepared[0],"joint")
    assert all(torch.equal(u,v) for u,v in zip(fixed,original,strict=True))
    value,natural,guard = train.objective(y,prepared,arm)
    reference = previous.base.objective(y,prepared[0],"joint")
    assert torch.equal(guard,reference[2]) and natural>=reference[1]
    torch.testing.assert_close(value,.8*natural+.2*guard)
    grad, = torch.autograd.grad(value,y)
    base, = torch.autograd.grad(reference[0],y)
    assert grad.isfinite().all() and torch.equal(grad[1::2],base[1::2])
    if scale>=.001 and arm!="local":
        assert not torch.equal(grad[::2],base[::2])


def test_recipe_and_unknown_loss():
    assert train.TRAINING["huber_width"]==.005
    assert train.TRAINING["huber_free"]==.001
    assert train.TRAINING["log_scale"]==.01
    assert train.TRAINING["overrun_weight"]==.06
    assert train.TRAINING["interval_samples"]==8192
    assert train.ARMS==loss.ARMS==("local","joint","log")
    with pytest.raises(ValueError):
        train.objective(None,None,"static")
