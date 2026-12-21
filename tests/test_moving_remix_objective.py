"""Algebra and synthetic waveform checks for the training-only fader penalty."""
from itertools import product

import pytest
import torch

from stemgenrt import moving_fader_objective as risk


def solve(q):
    q = q.double().reshape(-1,3,3)
    bases = risk.square_bases(q)
    moves = risk.maximizing_direction(q,bases)
    result = risk.worst_extra(q,bases)
    full = torch.cat((moves,torch.zeros_like(moves[:,:1])),dim=1)
    assert ((full.amax(1)-full.amin(1))<=1.+1.e-14).all()
    assert not moves.requires_grad
    return result,moves


@pytest.mark.parametrize("x,y",list(product([0.,.25,.9,1.],[0.,.125,.6,1.])))
def test_known_maximum(x,y):
    # d^2 - (b-x*d)^2 - (v-y*d)^2 has a unique optimum up to polarity.
    q = torch.tensor([[1.-x*x-y*y,x,y],[x,-1.,0.],[y,0.,-1.]],dtype=torch.float64)
    value,move = solve(q)
    torch.testing.assert_close(value,torch.ones_like(value),atol=1.e-14,rtol=1.e-14)
    chosen = move[0]*move[0,0].sign()
    torch.testing.assert_close(chosen,q.new_tensor([1.,x,y]),atol=1.e-14,rtol=1.e-14)


@pytest.mark.parametrize("seed",range(5))
def test_direct_grid_and_singular_directions(seed):
    g = torch.Generator().manual_seed(seed)
    x,y = torch.randn(2,48,3,3,generator=g,dtype=torch.float64)
    rank_one = x[:,:,:1]@x[:,:,:1].transpose(1,2)
    q = torch.cat((x@x.transpose(1,2)-y@y.transpose(1,2),rank_one,-rank_one))
    values,moves = solve(q)
    assert (values[96:]<=1.e-13).all()
    gains = q.new_tensor(list(product([0.,.25,.5,.75,1.],repeat=4)))
    levels = gains[:,:3]-gains[:,3:]
    grid = ((levels@q)*levels).sum(-1).amax(1)
    assert (grid<=values+1.e-12).all()
    torch.testing.assert_close(grid[48:],values[48:],atol=1.e-12,rtol=1.e-12)
    torch.testing.assert_close((moves[:,None,:]@q@moves[:,:,None]).flatten(),values,
                               atol=1.e-12,rtol=1.e-12)


def test_interior_derivative_and_ties():
    q = torch.tensor([[[1.,.2,.3],[.2,-1.,0.],[.3,0.,-1.]]],dtype=torch.float64)
    q.requires_grad_()
    value,move = solve(q)
    grad = torch.autograd.grad(value.sum(),q)[0]
    row = q.new_tensor([1.,.2,.3])
    torch.testing.assert_close(grad[0],row[:,None]*row[None,:])
    torch.testing.assert_close(move[0],row)
    tie = torch.zeros_like(q,requires_grad=True)
    v,s = solve(tie)
    assert v.item()==0. and s.count_nonzero()==0
    assert not torch.count_nonzero(torch.autograd.grad(v.sum(),tie)[0])


def test_alternating_errors_cancel_under_one_setting():
    dry = torch.ones(1,2,65536)
    truth = torch.zeros(1,4,2,65536)
    truth[:,3] = dry
    old,new = truth.clone(),truth.clone()
    for i in range(8):
        block = slice(i*8192,(i+1)*8192)
        z = new if i%2 else old
        z[:,0,:,block] = 1.
        z[:,3,:,block] = 0.
    prepared = risk.statistics(old,truth,dry)
    assert risk.overrun(new,truth,prepared,"static").item()==0.
    assert risk.overrun(new,truth,prepared,"joint").item()==.5
    for arm in ("joint","static"):
        assert not risk.overrun(old,truth,prepared,arm).item()


@pytest.mark.parametrize("scale",[0.,1.e-7,.01,1.,5.])
def test_regular_and_intervention_terms(scale):
    g = torch.Generator().manual_seed(901)
    truth,delta,other = torch.randn(3,4,4,2,2048,generator=g)*scale
    dry = truth.sum(1)
    old,y = truth+.1*delta,truth+other
    prepared = risk.targets(old,truth,dry)
    for arm in risk.ARMS:
        fixed = risk.objective(old,prepared,arm)
        assert all(torch.equal(u,v) for u,v in zip(fixed,risk.base.objective(old,prepared[0],"joint"),
                                                   strict=True))
    values = [risk.objective(y,prepared,arm) for arm in risk.ARMS]
    full,penalty,protection = [torch.stack(row) for row in zip(*values,strict=True)]
    assert torch.equal(protection,protection[0].expand(3))
    assert penalty[1]>=penalty[2]>=penalty[0]
    torch.testing.assert_close(full,.8*penalty+.2*protection)
    if scale==0.:
        assert full.count_nonzero()==0
    else:
        assert penalty[1]>penalty[0]
    y[1::2] = truth[1::2]
    for idx,arm in enumerate(risk.ARMS):
        _,natural,guard = risk.objective(y,prepared,arm)
        assert torch.equal(natural,penalty[idx]) and not guard


@pytest.mark.parametrize("fault",["shape","dtype","extra","grad","axis","query","device_bank",
                                   "wrong_arm","truth","frozen","box","group","count","levels"])
def test_invalid_move_inputs(fault):
    x = torch.zeros(4,4,2,2048)
    dry = x.sum(1)
    stats = risk.statistics(x,x,dry)
    q = torch.zeros(3,3,3,dtype=torch.float64)
    bank = risk.square_bases(q)
    with pytest.raises(ValueError):
        if fault=="shape":risk.statistics(x[:,:3],x,dry)
        if fault=="dtype":risk.statistics(x,x.double(),dry)
        if fault=="extra":risk.statistics(x,x,dry[:1])
        if fault=="grad":risk.statistics(x,x,dry.requires_grad_())
        if fault=="axis":risk.moments(x[:,:3,:,1:],stats[1])
        if fault=="query":risk.maximizing_direction(q.float(),bank)
        if fault=="device_bank":risk.maximizing_direction(q,bank.float())
        if fault=="wrong_arm":risk.overrun(x,x,stats,"local")
        if fault=="truth":risk.overrun(x,x.clone().requires_grad_(),stats,"static")
        if fault=="frozen":risk.overrun(x,x,(stats[0].requires_grad_(),*stats[1:]),"joint")
        if fault=="box":risk.overrun(x,x,(stats[0][:,:7],*stats[1:]),"joint")
        if fault=="group":risk.statistics(x[...,1:],x[...,1:],dry[...,1:])
        if fault=="count":risk.maximizing_direction(q[:0],bank)
        if fault=="levels":risk.objective(x,None,"levels")
