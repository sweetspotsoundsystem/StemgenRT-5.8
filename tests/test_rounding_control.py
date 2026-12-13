"""Exact frame transport, per-sample differences and decision controls for rounding tests."""
import io
import numpy as np
import pytest
import torch

from stemgenrt import rounding_comparison as audit
from stemgenrt import rounding_evaluation as study


def simple(n,seed=104):
    rng=np.random.default_rng(seed)
    x=rng.normal(size=(2,n)).astype("f")
    def stems():
        a=rng.normal(size=(4,2,n)).astype("f")
        a[3]=x-((a[0]+a[1])+a[2])
        return a
    return x,{k:stems() for k in study.REPLAY}


@pytest.mark.parametrize("n",[1,128,1023,1024,1025,32769])
def test_consume_one_bank_at_a_time(n):
    buf=io.BytesIO()
    rows=[]
    for i in (3,17):
        _,v=simple(n,i)
        d=study.descriptor(v,n)
        study.transfer(buf,v)
        rows.append((d,v))
    assert buf.tell()==n*96*2
    buf.seek(0)
    for d,v in rows:
        out=study.receive(buf,d)
        assert all(np.array_equal(out[k],v[k]) for k in study.REPLAY)
    assert not buf.read()


@pytest.mark.parametrize("fault",["truncated","missing","bad_bytes","damaged","reordered","wrong_shape","nan","wrong_dtype"])
def test_transport_errors(fault):
    _,v=simple(129)
    d=study.descriptor(v,129)
    buf=io.BytesIO()
    study.transfer(buf,v)
    data=bytearray(buf.getvalue())
    if fault=="damaged":data[1]^=1
    if fault=="truncated":data.pop()
    if fault=="bad_bytes":d["bytes"]+=1
    if fault=="missing":v.pop("raw")
    if fault=="reordered":v=dict(reversed(list(v.items())))
    if fault=="nan":v["released"][0,1,5]=np.nan
    if fault=="wrong_dtype":v["raw"]=v["raw"].astype("d")
    if fault=="wrong_shape":v["raw"]=v["raw"][:,:1]
    with pytest.raises((ArithmeticError,ValueError,EOFError)):
        study.descriptor(v,129)
        study.receive(io.BytesIO(data),d)


@pytest.mark.parametrize("n",[17,1024,1025,32768,32769,66048])
def test_counter_tracks_both_added_and_removed_positions(n):
    bank={k:np.zeros((4,2,n),"f") for k in audit.NAMES}
    other={k:x.copy() for k,x in bank.items()}
    other["inward"][0,0,[0,-1]]=1.e-3
    other["repaired"][0,0,[1,-1]]=1.e-3
    other["raw"][1,1,0]=1.e-3
    flags=np.zeros(((n+1023)//1024,5),bool)
    changed=flags.copy()
    changed[0,1]=True
    changed[0,2]=True
    result=audit.counts(bank,other,flags,changed)
    m=result["locations"]
    assert m["added"]==m["removed"]==m["retained"]==1
    assert m["on_fallback_change"]==(2 if n<=1024 else 1) and m["after_fallback_change"]==0
    assert m["before_on_clean"]==m["after_on_clean"]==2
    assert result["comparison"]["inward"]["outside"]==result["comparison"]["repaired"]["outside"]==2
    assert result["comparison"]["released"]["outside"]==0


def test_tolerance_uses_cuda_value_and_strict_inequality():
    ref=np.array([0.,1.,-1.,.001],np.float32)
    y=ref+np.array([2.e-5,2.e-5,3.e-4,3.e-5],"f")
    mask,delta=audit.disagreement(y,ref)
    assert mask.tolist()==[False,False,True,True]
    assert delta.dtype==np.float64


@pytest.mark.parametrize("n",[1,128,32769])
def test_errors_use_all_stems_and_none_for_missing(n):
    _,bank=simple(n)
    y=bank["raw"]
    truth=[torch.from_numpy(x.copy()) if i!=1 else None for i,x in enumerate(y)]
    loss=study.errors(y,truth)
    assert loss[0]==loss[2]==loss[3]==0.
    assert loss[1]==pytest.approx(np.square(y[1].astype("d")).sum(),rel=1.e-13)


@pytest.mark.parametrize("starts",[[0],[1024,0],[4096,10240,0]])
def test_preserve_selected_order(starts):
    records=[simple(1024,s) for s in starts]
    archive={"input":np.stack([r[0] for r in records])}
    for device in ("native","cuda"):
        for key in study.REPLAY:
            archive[device+"_"+key]=np.stack([r[1][key] for r in records])
    dry,host,gpu=audit.flatten(archive,starts)
    assert np.array_equal(dry,np.concatenate([r[0] for r in records],axis=1))
    for key in study.REPLAY:
        assert np.array_equal(host[key],gpu[key])
        assert np.array_equal(host[key],np.concatenate([r[1][key] for r in records],axis=2))


@pytest.mark.parametrize("starts",[[],[0,0],[25],[-1024],[True],list(range(0,9216,1024))])
def test_bad_interval_selection(starts):
    with pytest.raises(ValueError):
        audit.flatten({},starts)


def result(outside):
    checks=dict(previous_exact=True,accepted_preserved=True,exact_residual=True)
    return dict(comparison={k:{"outside":v} for k,v in zip(audit.NAMES,[0,0,6222,outside],strict=True)},
                native=dict(checks),cuda=dict(checks))


def test_no_allowance_for_one_failed_sample():
    assert study.condition(result(0),6222) and not study.condition(result(1),6222)


@pytest.mark.parametrize("where",["previous_exact","accepted_preserved","exact_residual"])
@pytest.mark.parametrize("device",["native","cuda"])
def test_reject_failed_invariants(where,device):
    row=result(0);row[device][where]=False
    with pytest.raises(ArithmeticError):
        study.condition(row,6222)


@pytest.mark.parametrize("key",["released","raw","inward"])
def test_reject_changed_old_comparison(key):
    row=result(0);row["comparison"][key]["outside"]+=1
    with pytest.raises(ArithmeticError):
        study.condition(row,6222)
