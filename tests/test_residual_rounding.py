"""The playback change is confined to previously rejected, rounded proposals."""
import numpy as np
import pytest
import torch

from stemgenrt import residual_rounding as repair
from stemgenrt import rounding_comparison as replay
from stemgenrt import inward_protection as original


def fixture(seed=18,n=1024,lead=2,noise=False,level=3.e-5):
    rng=np.random.default_rng(seed)
    x=rng.normal(0.,.075,(2,n)).astype("f")
    b=rng.normal(0.,1.,(3,2,n)).astype("f")*np.float32(level)
    y=b+np.float32(.15*level)*rng.normal(0.,1.,(3,2,n)).astype("f")
    if lead<3:
        b[lead]+=x
        y[lead]+=x
    if noise:
        b+=rng.normal(0.,3.e-7,b.shape).astype("f")
        y+=rng.normal(0.,3.e-7,y.shape).astype("f")
    def finish(z):
        return torch.from_numpy(np.concatenate([z,(x-((z[0]+z[1])+z[2]))[None]],0))
    return torch.from_numpy(x),finish(b),finish(y)


def check_wave(x,b,r):
    assert torch.equal(r[3],x-((r[0]+r[1])+r[2]))
    assert torch.isfinite(r).all()
    for left in range(0,x.size(-1),1024):
        sl=slice(left,left+1024)
        for center in (0.,x[:,sl].double()):
            old,new=[(q[...,sl].double()-center).square().sum((1,2)) for q in (b,r)]
            assert (new<=old+1.e-12*torch.maximum(old,torch.ones_like(old))).all()


@pytest.mark.parametrize("length",[1,127,128,129,1023,1024,1025,2049,32768,32769])
@pytest.mark.parametrize("lead",[0,1,2,3])
def test_every_return_passes_original_source_bounds(length,lead):
    x,b,y=fixture(n=length,lead=lead)
    old,_=original.protect(x,b,y)
    result,proof=repair.protect(x,b,y)
    assert proof["blocks"]==(length+1023)//1024 and proof["source_inequalities"]==8*proof["blocks"]
    assert proof["violations"]==0 and result.dtype==torch.float32
    check_wave(x,b,result)
    for at in range(0,length,1024):
        sl=slice(at,at+1024)
        if not torch.equal(old[...,sl],b[...,sl]):
            assert torch.equal(result[...,sl],old[...,sl])


@pytest.mark.parametrize("level",[.025,.001,3.e-5,1.e-6,0.])
def test_unmodified_candidate_reconstructs_base(level):
    x,b,_=fixture(level=level)
    value,proof=repair.protect(x,b,b)
    assert torch.equal(value,b) and proof["changed_blocks"]==0


@pytest.mark.parametrize("seed",[18,31])
def test_generated_vocal_disagreements(seed):
    outputs=[];originals=[]
    for noise in (False,True):
        x,b,y=fixture(seed=seed,noise=noise)
        before,after,failed,used=repair.comparison(x[None],b[None],y[None])
        prior,_=original.protect(x,b,y)
        assert torch.equal(before[0],prior)
        check_wave(x,b,after[0])
        if not failed.item():assert torch.equal(before,after)
        if used.item():assert failed.item()
        originals.append(before[0].numpy())
        outputs.append(after[0].numpy())
    # The acceptance decision can vary with float64 reduction order.
    assert replay.disagreement(*outputs)[0].sum()<=replay.disagreement(*originals)[0].sum()


@pytest.mark.parametrize("who",[0,1,2,3])
def test_repair_must_never_change_the_previous_record(who):
    x,b,y=fixture(64,lead=who)
    old,_=original.protect(x,b,y)
    bank={k:z.numpy() for k,z in zip(("released","raw","inward"),[b,y,old],strict=True)}
    result,flags,details=replay.recover(x.numpy(),bank,"cpu")
    assert np.array_equal(result,repair.protect(x,b,y)[0].numpy())
    assert flags.shape==(1,5) and flags.dtype==np.bool_
    assert details["exact_residual"] and details["previous_exact"] and details["accepted_preserved"]
    wrong=old.clone()
    wrong[0,0,1]+=.01
    wrong[3]=x-((wrong[0]+wrong[1])+wrong[2])
    with pytest.raises(ArithmeticError):
        replay.recover(x.numpy(),bank|{"inward":wrong.numpy()},"cpu")


@pytest.mark.parametrize("fault",["nan","wrong_dtype","wrong_channel","inconsistent","wrong_size"])
def test_malformed_controls_fail(fault):
    x,b,y=fixture()
    if fault=="nan":y[2,0,0]=float("nan")
    if fault=="wrong_dtype":x=x.double()
    if fault=="wrong_channel":y=y[:3]
    if fault=="inconsistent":b[3,0,0]+=.25
    if fault=="wrong_size":x=x[:,:1000]
    with pytest.raises((ValueError,ArithmeticError)):
        repair.protect(x,b,y)


def test_silent_stems_and_stereo_zeros():
    x=torch.zeros(2,1024);b=torch.zeros(4,2,1024)
    result,proof=repair.protect(x,b,b)
    assert not result.any() and proof["changed_blocks"]==0


def test_finite_edge_of_nextafter():
    x,b,y=fixture(n=1024,lead=0)
    candidate=y[None]
    prior,offsets,radii,_,_=repair.bounds._direction_and_limit(x[None],b[None],candidate)
    step=repair.one_step(x[None],candidate,prior,offsets,radii)
    assert torch.isfinite(step).all()
    z=step[:,:3]
    for goal in (torch.inf,-torch.inf):
        neighbor=torch.nextafter(candidate[:,:3],torch.full_like(z,goal))
        assert ((z>=neighbor) if goal<0 else (z<=neighbor)).all()
