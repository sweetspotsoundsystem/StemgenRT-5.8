import math,pytest
from collections import Counter
import numpy as np
import torch
from stemgenrt import stem_history as h


def tensors(seed=42,dtype=torch.float64):
    r=torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn((3,4,2,65536),generator=r,dtype=dtype).unbind()


def test_schedule():
    assert h.STEPS==2240
    visit=[h.assignment(i)for i in range(1,2241)]
    for start in range(0,2240,8):
        assert {(a,b)for a,b,_ in visit[start:start+8]}=={(i,j)for i in (0,1)for j in h.SPLICES}
    assert set(Counter(visit[:1024]).values())=={1}
    assert len(set(visit[:1024]))==1024
    assert set(Counter((a,b)for a,b,_ in visit).values())=={280}
    assert Counter(u for _,_,u in visit[:1024])=={k:8 for k in range(128)}


@pytest.mark.parametrize("step",[0,2241,-1,1.,True,None])
def test_step(step):
    with pytest.raises(ValueError):h.assignment(step)


@pytest.mark.parametrize("index",[0,1])
@pytest.mark.parametrize("duration",h.SPLICES)
@pytest.mark.parametrize("offset",[0,1,63,95,127])
def test_preceding_audio_only(index,duration,offset):
    x=torch.zeros(2,2,h.WARM+h.LENGTH,dtype=torch.float64)
    x[0,0]=1.
    x[1,1]=1.
    row=h.splice(x,index,duration,offset)
    s=h.WARM-offset
    assert torch.equal(row[:,:s-duration],x[1-index,:,:s-duration])
    assert torch.equal(row[:,s:],x[index,:,s:])
    assert torch.equal(row[:,h.WARM:],x[index,:,h.WARM:])
    torch.testing.assert_close(row.square().sum(0),torch.ones(row.size(-1),dtype=row.dtype),rtol=1.e-13,atol=1.e-13)
    if duration:
        assert (row[:,s-duration:s]>0.).all()
        assert (row[index,s-duration:s].diff()>0.).all()


@pytest.mark.parametrize("step",[1,2,45,140,141,1121,2101,2240])
def test_full_batch(step):
    x=torch.arange(7*2*153600,dtype=torch.float32).reshape(7,2,-1)
    y=x.clone()
    out=h.training_batch(x,step)
    assert torch.equal(x,y) and torch.equal(out[:7],x)
    if step==1:assert out is x
    else:
        assert len(out)==8
        idx,duration,offset=h.assignment(step)
        a=h.WARM-offset-duration
        assert torch.equal(out[7,:,:a],x[2-2*idx,:,:a])
        assert torch.equal(out[7,:,h.WARM:],x[2*idx,:,h.WARM:])


@pytest.mark.parametrize("bad",range(10))
def test_splice_limits(bad):
    x=torch.zeros(2,2,h.WARM+h.LENGTH)
    i,d,s=0,0,110
    if bad==0:x=x[:1]
    elif bad==1:x=x.long()
    elif bad==2:x.requires_grad_(True)
    elif bad==3:i=2
    elif bad==4:d=384
    elif bad==5:s=128
    elif bad==6:s=-1
    elif bad==7:i=True
    elif bad==8:d=False
    elif bad==9:s=0.
    with pytest.raises(ValueError):h.splice(x,i,d,s)


@pytest.mark.parametrize("seed",[1,2,3,4])
def test_decomposition(seed):
    x,y,t=tensors(seed)
    d=x-t
    p=h.axes(d)
    avg=d.mean(0,keepdim=True)
    torch.testing.assert_close(p.square().sum(0),(d-avg).square().sum(0),rtol=1.e-11,atol=1.e-12)
    torch.testing.assert_close(h.axes(d+avg),p,rtol=1.e-11,atol=1.e-12)
    coords=p.reshape(3,2,16,4096)
    torch.testing.assert_close(h.energy(p),coords.square().mean((1,3)))


@pytest.mark.parametrize("dtype",[torch.float32,torch.float64])
def test_learn_only_on_lagging_outputs(dtype):
    # Check an algebraic derivative on synthetic waveform values. No model,
    # optimizer, training state or learned parameters are present.
    x,y,t=tensors(dtype=dtype)
    x.requires_grad_(True)
    y.requires_grad_(True)
    direct,transfer,stats=h.contrasts(x,y,t)
    assert transfer.isfinite() and direct.isfinite() and not stats.requires_grad
    err,alt=(h.axes(z.detach()-t)for z in (x,y))
    a,b=h.energy(err),h.energy(alt)
    dx,dy=torch.autograd.grad(transfer,(x,y))
    assert torch.isfinite(dx).all() and torch.isfinite(dy).all()
    for g,e,teacher in ((dx,err,a<=b),(dy,alt,b<=a)):
        # Independent orthogonal projections isolate the teacher for each window.
        projected=h.axes(g).reshape(3,2,16,4096)
        assert torch.amax(torch.abs(projected.permute(0,2,1,3)[teacher]))<1.e-11
        dot=(projected*e.reshape_as(projected)).sum((1,3))
        assert (dot[~teacher]>0.).all()
        assert torch.abs(g.sum(0)).max()<1.e-11
    rev,second,z=h.contrasts(y,x,t)
    torch.testing.assert_close(transfer,second)
    torch.testing.assert_close(stats[3],z[4])
    torch.testing.assert_close(stats[4],z[3])


@pytest.mark.parametrize("allzero",[True,False])
def test_ties(allzero):
    x,y,t=tensors()
    if allzero:
        x=x*0.
        t=t*0.
    x.requires_grad_(True)
    b=x.clone().detach().requires_grad_(True)
    d,u,z=h.contrasts(x,b,t)
    assert u==0. and u.isfinite() and d.isfinite()
    assert (z[2:5]==0.).all()
    assert all(q.count_nonzero()==0 for q in torch.autograd.grad(u,(x,b)))


def test_channels_and_polarity():
    x,y,t=tensors()
    direct,loss,v=h.contrasts(x,y,t)
    for z in (lambda q:-q,lambda q:q.flip(1),lambda q:q*5.):
        a,b,s=h.contrasts(*[z(k)for k in (x,y,t)])
        torch.testing.assert_close(a,direct,atol=1.e-11,rtol=1.e-11)
        torch.testing.assert_close(b,loss,atol=1.e-11,rtol=1.e-11)


def test_details():
    t=torch.randn(2,4,2,h.LENGTH)
    y=torch.randn(8,4,2,h.LENGTH)
    assert h.additional(y[:7],t,1)==(None,[0.]*8)
    for step in 2,23,1681,2240:
        avg,z=h.additional(y,t,step)
        index,*_=h.assignment(step)
        d,u,m=h.contrasts(y[2*index],y[-1],t[index])
        assert z==m.tolist() and avg==.75*(.5*d+.5*u)
    with pytest.raises(ValueError):h.additional(y,t,1)
    with pytest.raises(ValueError):h.additional(y[:7],t,2)
    with pytest.raises(ValueError):h.additional(y,t.requires_grad_(True),2)


@pytest.mark.parametrize("bad",[[0.]*7,[math.nan]+[0.]*7,[.1]*7+[-.1],[1.]*8,[0.,0.,1.1]+[0.]*5])
def test_check_log(bad):
    with pytest.raises(ValueError):h.check_log(20,bad)
    with pytest.raises(ValueError):h.check_log(1,[.1]*8)
