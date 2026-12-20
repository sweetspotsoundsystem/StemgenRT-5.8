"""Algebraic controls using artificial stereo tensors only."""
import pytest
import torch

from stemgenrt import adaptive_remix_analysis as analysis

H,L = analysis.H,analysis.L
DEVICE = torch.device("cpu")


def synthetic(batch=1,n=H):
    rng = torch.Generator().manual_seed(batch+n)
    data = lambda *shape:torch.randn(shape,generator=rng)
    return (data(batch,4,2,n),data(batch,4,2,H),data(batch,n//H+1,2,3,4*L)*.07,
            analysis.model.taper(),analysis.selectors(DEVICE))


def test_partition():
    masks = analysis.selectors(DEVICE)
    assert masks.all(0).sum().item()==0 and torch.equal(masks.sum(0),torch.ones((3,4*L)))
    assert masks.sum((1,2)).tolist()==[3,24,6,48,3,24]


@pytest.mark.parametrize("dest",range(3))
@pytest.mark.parametrize("src",range(4))
@pytest.mark.parametrize("tap",range(L))
@pytest.mark.parametrize("mode",range(2))
def test_basis(dest,src,tap,mode):
    base,past,w,window,masks = synthetic(1,2*H)
    w.zero_()
    w[:,0,mode,dest,src*L+tap] = -.125
    w[:,1,mode,dest,src*L+tap] = .25
    w[:,2,mode,dest,src*L+tap] = .375
    out = analysis.split(base,past,w,window,masks)
    idx = (0 if dest==src else (4 if src==3 else 2))+int(tap>0)
    expected = torch.zeros_like(out)
    shift = analysis.model.TAPS[tap]
    both = torch.cat((past,base),-1)[0,src,:,H-shift:3*H-shift].double()
    side = 1 if mode==0 else -1
    signal = (both[0]+side*both[1])/2
    a = torch.cat((-.125+.375*window.double(),.25+.125*window.double()))
    change = a*signal
    expected[idx,0,dest] = torch.stack((change,side*change))
    expected[idx,0,3] = -expected[idx,0,dest]
    torch.testing.assert_close(out,expected,rtol=2.e-6,atol=1.e-7)


@pytest.mark.parametrize("n",(H,3*H,19*H))
@pytest.mark.parametrize("batch",(1,3))
@pytest.mark.parametrize("scale",(0.,1.e-7,1.,100.))
def test_exact_change(n,batch,scale):
    base,past,w,window,masks = synthetic(batch,n)
    base,past = base*scale,past*scale
    dry = ((base[:,0]+base[:,1])+base[:,2])+base[:,3]
    base[:,3] = dry-((base[:,0]+base[:,1])+base[:,2])
    out = analysis.split(base,past,w,window,masks)
    assert torch.count_nonzero(out.sum(2))==0
    full = analysis.model.apply_filters(dry,base,past,w,window)
    for j in range(batch):
        target = base[j].flip(0)
        alternative = base[j].flip(1)
        r = analysis.reduce_parts(base[j],target,full[j],alternative,out[:,j])
        values = torch.tensor(r["direct"],dtype=torch.float64)
        gains = torch.tensor(r["gains"],dtype=torch.float64)
        start,stop,mask = (z.double()-target.double() for z in (base[j],full[j],alternative))
        for k,value in enumerate((start,stop,mask,.5*(mask+stop),mask+stop-start)):
            torch.testing.assert_close(values[:,k],value.square().sum((1,2)),atol=1.e-11,rtol=1.e-12)
        row,col = torch.triu_indices(9,9)
        prod = torch.zeros(4,9,9,dtype=torch.float64)
        prod[:,row,col] = prod[:,col,row] = torch.tensor(r["products"],dtype=torch.float64)
        torch.testing.assert_close(prod[:,:8,:8].sum((1,2)),values[:,1])
        torch.testing.assert_close(gains.sum(-1),values[:,0]-values[:,1])
        # Each group's assigned reduction splits its interactions equally between the two contributors.
        gap = -(prod[:,1:8,0]*2+prod[:,1:8,1:8].sum(2))
        torch.testing.assert_close(gains,gap,rtol=1.e-9,atol=1.e-10)


@pytest.mark.parametrize("j",range(5))
def test_dimensions(j):
    args = list(synthetic())
    args[j] = args[j][...,:-1]
    with pytest.raises(ValueError):analysis.split(*args)


@pytest.mark.parametrize("bad",("nan","inf","other","tap","shape","double"))
def test_missing_or_corrupt(bad):
    args = synthetic()
    base = args[0][0]
    parts = analysis.split(*args)[:,0]
    dry = ((base[0]+base[1])+base[2])+base[3]
    y = analysis.model.apply_filters(dry[None],*args[:-1])[0]
    if bad in ("nan","inf"):parts[0,1,0,3]=float(bad)
    if bad=="other":parts[:,3].zero_()
    if bad=="tap":parts[2].zero_()
    if bad=="shape":parts=parts[1:]
    if bad=="double":y=y.double()
    with pytest.raises((ValueError,ArithmeticError)):analysis.reduce_parts(base,base,y,base,parts)


def test_guard():
    with pytest.raises((KeyError,ValueError,RuntimeError)):analysis.trace({},None,None,None)
