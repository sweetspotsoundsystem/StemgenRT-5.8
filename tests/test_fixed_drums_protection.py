"""Development checks for block protection with immutable Drums."""
import numpy as np
import pytest
import torch
from stemgenrt import fixed_drums_protection as op


def bank(x, p):
    d, b, v = p
    return torch.stack((d, b, v, x - ((d+b)+v)))


def make(n, seed, dominant=0, level=.018):
    rng = np.random.default_rng(seed)
    x = torch.from_numpy((.075*rng.standard_normal((2,n))).astype("f"))
    base = rng.standard_normal((3,2,n)).astype("f")*np.float32(level)
    raw = base + np.float32(.15*level)*rng.standard_normal((3,2,n)).astype("f")
    if dominant < 3:
        base[dominant] += x.numpy()
        raw[dominant] += x.numpy()
    return x, bank(x,torch.from_numpy(base)), bank(x,torch.from_numpy(raw))


def verify(x, b, y, info):
    assert x.dtype == y.dtype == torch.float32
    assert y.shape == b.shape and torch.isfinite(y).all()
    assert b[0].numpy().tobytes() == y[0].numpy().tobytes()
    assert torch.equal(y[3],x-((y[0]+y[1])+y[2]))
    changed = 0
    for start in range(0,x.shape[1],1024):
        segment = slice(start,start+1024)
        a,c = (z[...,segment].double().numpy() for z in (b,y))
        changed += int(np.any(a!=c))
        for center in (0.,x[:,segment].double().numpy()):
            old,new = (np.sum(np.square(signal-center),axis=(1,2)) for signal in (a,c))
            assert np.all(new <= old + 1e-12*np.maximum(1e-30,old))
    n = (x.shape[1]+1023)//1024
    assert info == dict(blocks=n,changed_blocks=changed,violations=0,source_inequalities=n*8)


@pytest.mark.parametrize("mode", ["fixed","unrepaired","after"])
@pytest.mark.parametrize("length", [1,2,7,127,128,1023,1024,1025,2050,32769])
def test_partial_blocks_and_source_constraints(length,mode):
    x,b,r = make(length,9292+length,dominant=length%4)
    source = op.current.protect(x,b,r)[0] if mode=="after" else r
    before = [u.clone() for u in (x,b,source)]
    y,info = op.protect(x,b,source,mode=mode)
    verify(x,b,y,info)
    assert all(torch.equal(a,c) for a,c in zip((x,b,source),before,strict=True))


@pytest.mark.parametrize("mode", ["fixed","unrepaired","after"])
@pytest.mark.parametrize("stem", range(4))
@pytest.mark.parametrize("power", [0.,.5,1.])
def test_empty_sources_and_dependent_anchor(stem,power,mode):
    x,_,r = make(1031,365,dominant=stem)
    if power==0.:x.zero_()
    p = torch.zeros((3,*x.shape))
    if stem<3:p[stem] = power*x
    p[0][p[0]==0.] = -0.
    b = bank(x,p)
    candidate = bank(x,r[:3])
    y,info = op.protect(x,b,candidate,mode=mode)
    verify(x,b,y,info)


@pytest.mark.parametrize("scale", [.025,.001,.0001,.00003,.000015,.000003])
@pytest.mark.parametrize("rank", range(4))
def test_repair_is_restricted_to_rejected_blocks(scale,rank):
    items = [make(1024,638399+j,rank,scale) for j in range(4)]
    x,b,r = (torch.stack(q) for q in zip(*items,strict=True))
    a,y,failed,fixed = op.comparison(x,b,r)
    assert torch.equal(a,op._no_repair(x,b,r)[0])
    assert torch.equal(a[failed],b[failed])
    assert not (fixed & ~failed).any()
    assert torch.equal(a[~fixed],y[~fixed])
    for position,row in enumerate(items):
        out,info = op.protect(*row)
        assert torch.equal(out,y[position])
        verify(row[0],row[1],out,info)


def test_fixed_drums_can_still_change_all_other_outputs():
    x,b,r = make(4096,15936,3)
    y,info = op.protect(x,b,r)
    verify(x,b,y,info)
    assert info["changed_blocks"]>0 and all(not torch.equal(y[i],b[i]) for i in (1,2,3))


def test_sum_step_reaches_the_next_sum_without_moving_drums_or_bass():
    x,b,_ = make(1024,9810,0,3e-5)
    proposal = b[None]
    original = (b[0]+b[1])+b[2]
    y = op._adjust_sum(x[None],proposal,torch.ones_like(x[None],dtype=torch.float64),.125)[0]
    new = (y[0]+y[1])+y[2]
    adjacent = torch.nextafter(original,torch.full_like(original,torch.inf))
    assert torch.equal(y[:2],b[:2]) and torch.equal(y[3],x-new)
    assert ((new==original)|(new==adjacent)).all()
    assert ((new!=original)&(new==adjacent)).any()
    assert ((new==original)&(y[2]!=b[2])).any()


@pytest.mark.parametrize("seed", [11,219,701,3182])
def test_orthogonal_anchor_preserves_total_and_constraints(seed):
    x,b,_ = make(1024,seed)
    dry = x[None,None].double()
    initial = b[None,1:].double()
    anchor = op._anchor(initial,dry)
    torch.testing.assert_close(anchor.sum(1),initial.sum(1),rtol=1e-11,atol=1e-13)
    for ref in (0.,dry):
        assert torch.all((anchor-ref).square().sum((-2,-1)) <= (initial-ref).square().sum((-2,-1)) + 1e-15)


@pytest.mark.parametrize("which", ["base","candidate","input","nonfinite","mode","dtype","short"])
def test_bad_waveforms_are_rejected(which):
    x,b,r = make(83,17)
    if which=="base":b[3,1,0]+=1.
    if which=="candidate":r[3,0,-1]-=1.
    if which=="input":x=x[0]
    if which=="nonfinite":r[1,1,2]=torch.nan
    if which=="dtype":b=b.double()
    if which=="short":r=r[...,:-1]
    with pytest.raises(ValueError):
        op.protect(x,b,r,mode="unknown" if which=="mode" else "fixed")
