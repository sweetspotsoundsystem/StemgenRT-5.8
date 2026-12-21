"""Check the four distance inequalities against explicit stereo norms."""
import itertools

import pytest
import torch

from stemgenrt import pair_exchange as e


def data(seed,n=3,dtype=torch.float32):
    rng = torch.Generator().manual_seed(seed+142)
    sources = torch.randn(n,4,2,e.H,generator=rng,dtype=dtype)
    dry = sources.sum(1,keepdim=True)
    old = e.reassemble(dry,sources[:,:3])
    demand = .2*torch.randn(n,6,2,e.H,generator=rng,dtype=dtype)
    return dry,old,demand,e.taper().to(dtype)


def sq(t):
    return t.square().flatten(-2).sum(-1)[...,None,None]


def growth(x,y,z,d):
    return torch.stack(tuple(sq(v+d)-sq(v) for v in (y,y-x,-z,x-z))).amax(0)


@pytest.mark.parametrize("seed",range(18))
def test_coordinates_and_maximum_increase(seed):
    x,old,d,_ = data(seed,dtype=torch.float64)
    y,z=e.pairs(old)
    p,b=.5*(y-z),y+z-x
    for i,(j,k) in enumerate(itertools.combinations(range(4),2)):
        assert torch.equal(y[:,i],old[:,j])
        assert torch.equal(z[:,i],old[:,k])
    torch.testing.assert_close(e.excess(p,x,b,d),growth(x,y,z,d),atol=4.e-12,rtol=1.e-12)
    total = old.new_zeros(old.shape)
    for i,(j,k) in enumerate(itertools.combinations(range(4),2)):
        total[:,j]+=d[:,i]/3.
        total[:,k]-=d[:,i]/3.
    torch.testing.assert_close(e.aggregate(d),total[:,:3],atol=1.e-15,rtol=1.e-12)
    torch.testing.assert_close(total.sum(1),torch.zeros_like(x[:,0]),atol=1.e-15,rtol=1.e-12)


@pytest.mark.parametrize("seed",range(21))
@pytest.mark.parametrize("allow_parallel",[False,True])
@pytest.mark.parametrize("strength",[.015,.6,5.])
def test_independent_root_and_balls(seed,allow_parallel,strength):
    x,old,d,w=data(seed,dtype=torch.float64)
    y,z=e.pairs(old)
    p,b=.5*(y-z),y+z-x
    d=d*w*strength
    a,budget=e.anchor(p,x,b,w)
    raw=d
    if not allow_parallel:
        d=raw-x*w*((x*raw).sum((-1,-2),keepdim=True)/(x.square()*w).sum((-1,-2),keepdim=True))
        torch.testing.assert_close(e.remove_parallel(x,raw,w),d,rtol=1.e-12,atol=1.e-14)
        assert e.inner(x,d).abs().max()<2.e-12
    assert (growth(x,y,z,-a)<=-budget+1.e-11).all()
    torch.testing.assert_close(sq(a),budget,atol=1.e-12,rtol=1.e-12)
    result=e.constrain(p,x,b,raw,w,allow_parallel)
    if not allow_parallel:
        assert e.inner(x,result).abs().max()<2.e-12
    assert (growth(x,y,z,result)<=5.e-11).all()
    # Find the first admissible point along the same segment using bisection.
    q=growth(x,y,z,d).clamp_min(0.)
    dist=sq(d+a)
    lo,hi=torch.zeros_like(q),torch.ones_like(q)
    for _ in range(47):
        t=(lo+hi)*.5
        bad=(1.-t)*q-t*budget-(1.-t)*t*dist>0.
        lo,hi=torch.where(bad,t,lo),torch.where(bad,hi,t)
    gap=torch.sqrt(sq(result-(d-hi*(d+a))))
    assert (gap<=(e.ROUND*1.001)*torch.sqrt(dist)+1.e-10).all()
    safe=growth(x,y,z,d)<-1.e-9
    inside=d if allow_parallel else e.remove_parallel(x,raw,w)
    assert torch.where(safe,result==inside,True).all()
    # Exchanging the names of the two stems has to negate the transfer.
    reverse=e.constrain(-p,x,b,-raw,w,allow_parallel)
    assert torch.equal(result,-reverse)


@pytest.mark.parametrize("seed",range(13))
def test_changing_gain_along_dry_without_increasing_either_error(seed):
    y=torch.zeros(1,1,2,128,dtype=torch.float64)
    x=y.clone()
    x[...,20+seed]=1.
    u=y.clone()
    u[...,80+seed]=1.
    y,z=.25*x+u,.25*x-u
    d=.1*x
    args=(u,x,y+z-x,d,e.taper().double())
    blocked=e.constrain(*args,False)
    moved=e.constrain(*args,True)
    assert blocked.abs().max()<1.e-14
    assert (growth(x,y,z,moved)<0).all()
    assert (moved*x).sum()>.05
    assert (moved*u).sum()<0


@pytest.mark.parametrize("seed",range(9))
@pytest.mark.parametrize("kind",["silence","thin","small","shared","phase","loud","equal","edges","single","inactive"])
@pytest.mark.parametrize("parallel",[False,True])
def test_precision_and_degeneracy(seed,kind,parallel):
    x,b,d,w=data(seed,n=5)
    if kind=="silence":
        b.zero_()
    elif kind=="thin":
        b[:,1:]*=1.e-5
    elif kind=="small":
        b*=1.e-14
        d*=1.e-14
    elif kind=="shared":
        b=b[:,:1]+1.e-6*b
    elif kind=="phase":
        b[:,3]=-b[:,:3].sum(1)+1.e-5*b[:,3]
    elif kind=="loud":
        b*=50.
        d*=25.
    elif kind=="equal":
        d.zero_()
    elif kind=="edges":
        b[...,1:-1]=0.
        d[...,1:-1]=0.
    elif kind=="single":
        b[:,1:]=0.
    elif kind=="inactive":
        b[:,seed%3]=0.
    x=b.sum(1,keepdim=True)
    old=e.reassemble(x,b[:,:3])
    result=e.transform(x,old,d,w,parallel)
    assert torch.isfinite(result).all()
    assert torch.equal(e.reassemble(x,result[:,:3]),result)
    assert torch.equal(result[...,[0,-1]],old[...,[0,-1]])
    assert torch.equal(result,-e.transform(-x,-old,-d,w,parallel))
    if kind in ("silence","single","equal","edges"):
        assert torch.equal(result,old)
    for c in (0.,x.double()):
        a=sq(old.double()-c)
        z=sq(result.double()-c)
        assert (z<=1.00813*a).all()
        assert not z[a==0.].any()


@pytest.mark.parametrize("seed",range(10))
@pytest.mark.parametrize("parallel",[True,False])
def test_conservation_when_input_order_changes(seed,parallel):
    x,old,d,w=data(seed)
    out=e.transform(x,old,d,w,parallel)
    sequence=list(itertools.permutations(range(4)))[2*seed+1]
    pairs=list(itertools.combinations(range(4),2))
    values=[]
    for i,j in pairs:
        a,b=sequence[i],sequence[j]
        index=pairs.index(tuple(sorted((a,b))))
        values.append(d[:,index] if a<b else -d[:,index])
    var=e.transform(x,old[:,sequence],torch.stack(values,dim=1),w,parallel)
    torch.testing.assert_close(var,out[:,sequence],atol=2.e-6,rtol=2.e-6)


@pytest.mark.parametrize("k",range(9))
def test_incompatible(k):
    x,old,d,w=data(35)
    args=[x,old,d,w,True]
    args[k%5]=[x[:,:,0],old[:,:2],d[:,:4],w[1:],1,x.double(),old.double(),d.double(),w.double()][k]
    with pytest.raises(ValueError):
        e.transform(*args)
