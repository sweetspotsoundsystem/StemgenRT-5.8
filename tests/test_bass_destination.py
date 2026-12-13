"""State-free tests of decisions, guarded transfer, alignment and repeatability."""
from itertools import product

import pytest
import torch

from stemgenrt import bass_destination as model

LENGTH = model.spectrum.LENGTH


def record(**updates):
    x = dict(input=100., bass=25., drums=.7, vocals=.3, other=30., residual=25.,
             other_to_input=40., residual_to_input=35., dry_low=.3, bass_low=.4)
    x.update(updates)
    if model.large_proposal(x)[1]:
        x.update(joint_vocals=.6, joint_drums=.4, joint_sha256="a"*64, repeat_sha256="a"*64)
    else:
        x.update(dict.fromkeys(model.JOINT))
    return x


@pytest.mark.parametrize("close,quiet,peer,self", list(product((0,1,2),repeat=4)))
def test_all_decisions(close, quiet, peer, self):
    # 0, 1, 2 correspond to below, equal and above the limit.
    x = record(other_to_input=10., residual_to_input=9.+close, other=4., residual=3.+quiet)
    x.update(joint_drums=.2*peer, joint_vocals=.8, drums=.7, vocals=.3*self)
    control = model.decide(x)
    good = close != 2
    assert control == dict(strong=True, large=True, both_distances=good and quiet<2,
                           same=good and min(quiet,self)<2,
                           joint_only=good and peer<2, joint=good and min(quiet,peer)<2)


@pytest.mark.parametrize("x", [0., 2.647039, 2.64704, 2.648, 100.])
@pytest.mark.parametrize("dx,by", product([0., .499, .5, .501, 1.],repeat=2))
def test_spectrum_and_activity(x,dx,by):
    r=record(input=x, dry_low=dx, bass_low=by, bass=x*.4)
    decisions=model.decide(r)
    assert decisions["strong"] == decisions["large"] == (x>=2.64704 and max(dx,by)<.5)


@pytest.mark.parametrize("v,accepted", [(0,False),(9.9,False),(10.,False),(10.1,True),(200.,True)])
def test_size_boundary(v,accepted):
    d=model.decide(record(bass=v))
    assert d["strong"] and d["large"] is accepted
    assert accepted or sum(d.values())==1


@pytest.mark.parametrize("field", model.FIELDS + ("joint_drums","joint_vocals"))
@pytest.mark.parametrize("bad", [float("inf"),float("nan"),-1.,True,None])
def test_invalid_power(field,bad):
    r=record()
    r[field]=bad
    with pytest.raises(ValueError):
        model.decide(r)


@pytest.mark.parametrize("field", model.FIELDS + model.JOINT)
def test_missing_field(field):
    r=record()
    del r[field]
    with pytest.raises(ValueError):
        model.decide(r)


@pytest.mark.parametrize("key", ["joint_sha256", "repeat_sha256"])
@pytest.mark.parametrize("value", [None, "", "X"*64, "f"*64, "a"*63, False])
def test_confirmed_joint_estimate(key,value):
    r=record()
    r[key]=value
    with pytest.raises(ValueError):
        model.decide(r)


@pytest.mark.parametrize("key", model.JOINT)
def test_unused_joint_is_absent(key):
    r=record(bass=5.)
    r[key]=record()[key]
    with pytest.raises(ValueError):
        model.decide(r)


def tones(f, level):
    t=torch.arange(LENGTH,dtype=torch.float64)
    z=torch.sin(2*torch.pi*f*t/44100.).float()
    dry=torch.stack((z, -.4*z))[None]
    y=torch.zeros_like(dry)
    return dry, model.spectrum.pack(dry,y,dry*level,y)


@pytest.mark.parametrize("freq,level", [(60,1.),(1000,.1),(1000,.0),(900,.25)])
def test_no_joint_on_small_or_low(freq,level):
    x,s=tones(freq,level)
    def forbidden():
        raise AssertionError("Unexpected extra model call")
    out=model.apply(x,s,forbidden)
    assert out.data_ptr()!=s.data_ptr()
    assert model.identical(out,s)


@pytest.mark.parametrize("field", ["wrong_shape","other_dtype","nonfinite","grad","mutated","signed_zero"])
def test_joint_repeat_checks(field):
    x,s=tones(1000,1.)
    response=torch.zeros_like(s)
    seen=[]
    def fn():
        seen.append(True)
        if field=="wrong_shape":
            return response[...,1:]
        if field=="other_dtype":
            return response.double()
        if field=="nonfinite":
            response[0,0,1,0]=torch.nan
        if field=="grad":
            return response.requires_grad_(True)
        if len(seen)==2:
            response[0,0,0,0]=1. if field=="mutated" else -0.
        return response
    with pytest.raises((ArithmeticError,ValueError)):
        model.apply(x,s,fn)


@pytest.mark.parametrize("name", model.ARMS)
@pytest.mark.parametrize("peer", [False,True])
def test_exact_result(name,peer):
    x,s=tones(1000,1.)
    y=s.clone()
    joint=torch.zeros_like(s)
    joint[:,3 if peer else 0]=x
    calls=[]
    def reference():
        calls.append(1)
        return joint
    out=model.apply(x,s,reference,name)
    assert calls==[1,1]
    assert model.identical(y,s)
    expected = name in ("large","strong","same") or (peer and name in ("joint","joint_only"))
    edited = model.spectrum.transfer(x,s,torch.tensor([expected]),"strong")
    assert model.identical(out,edited)
    assert model.identical(out[:,(0,2)],s[:,(0,2)])
    assert torch.equal(out[:,3],x-((out[:,0]+out[:,1])+out[:,2]))
    assert torch.equal(out[:,1,...,0],s[:,1,...,0]) and torch.equal(out[:,1,...,-1],s[:,1,...,-1])


@pytest.mark.parametrize("invalid", ["residual", "length", "grad", "name", "missing", "batch"])
def test_wrong_grid_or_sources(invalid):
    x,s=tones(1000,1.)
    name="joint"
    ref=lambda:torch.zeros_like(s)
    if invalid=="residual":
        s[0,3,0,-1]=.1
    elif invalid=="length":
        x=x[...,:-1]
    elif invalid=="grad":
        x.requires_grad_()
    elif invalid=="name":
        name="dry"
    elif invalid=="missing":
        ref=None
    else:
        x=x.repeat(2,1,1)
    with pytest.raises(ValueError):
        model.apply(x,s,ref,name)
