"""Check the matched controls, decision boundaries and blocked execution paths."""
import json
import math
import numpy as np
import pytest
import torch

from stemgenrt import fixed_drums_metrics as scores
from stemgenrt import fixed_drums_evaluation as job


def row():
    proof = dict(blocks=54,changed_blocks=42,source_inequalities=432,violations=0)
    modes = (*scores.FROZEN,*scores.MODES)
    return dict(frames=55296,mix_energy=1.,target_energy=[1.]*4,
                errors={s:[1.]*4 for s in modes},hashes={s:"a"*64 for s in modes},
                exact_residual=True,proofs={k:proof.copy() for k in scores.MODES},
                unchanged_accepted_blocks=True,recovered_blocks=0,
                drum_hashes={k:"1"*64 for k in ("released",*scores.MODES)})


@pytest.mark.parametrize("kind",scores.KINDS)
@pytest.mark.parametrize("arm",scores.MODES)
def test_corrupt_control(kind,arm):
    v=row()
    scores.validate(kind,v)
    v["drum_hashes"][arm]="b"*64
    with pytest.raises(ValueError):scores.validate(kind,v)


@pytest.mark.parametrize("kind",scores.KINDS[1:])
@pytest.mark.parametrize("arm",scores.MODES)
def test_all_muted_or_solo_constraints(kind,arm):
    v=row()
    idx=scores.ROLES.index(kind.split("_")[0])
    v["errors"][arm][idx]+=.00001
    with pytest.raises(ValueError):scores.validate(kind,v)


@pytest.mark.parametrize("target",["blocks","changed_blocks","source_inequalities","violations"])
@pytest.mark.parametrize("arm",scores.MODES)
@pytest.mark.parametrize("value",[-1,False,1001])
def test_detect_incomplete_proof(target,arm,value):
    v=row()
    v["proofs"][arm][target]=value
    with pytest.raises(ValueError):scores.validate("natural",v)


@pytest.mark.parametrize("field",["exact_residual","frames","mix_energy","unchanged_accepted_blocks",
                                  "recovered_blocks","hashes","target_energy","drum_hashes","errors","proofs"])
def test_incomplete_output(field):
    v=row()
    v[field]=False if field in ("exact_residual","unchanged_accepted_blocks","recovered_blocks") else (
        -1 if field in ("mix_energy","frames") else {})
    with pytest.raises(ValueError):scores.validate("natural",v)


@pytest.mark.parametrize("arm",scores.FROZEN+scores.MODES)
@pytest.mark.parametrize("value",[True,-1.,math.nan,math.inf])
def test_invalid_energies(arm,value):
    v=row()
    v["errors"][arm][2]=value
    with pytest.raises(ValueError):scores.validate("natural",v)


def test_recovery_proof_matches_full_hash_and_changed_count():
    v=row()
    v["hashes"]["fixed"]="2"*64
    with pytest.raises(ValueError):scores.validate("natural",v)
    v["recovered_blocks"]=1
    with pytest.raises(ValueError):scores.validate("natural",v)
    v["proofs"]["fixed"]["changed_blocks"]+=1
    scores.validate("natural",v)


def test_changed_accepted_block_rejected():
    a=torch.zeros(4,2,55296)
    b=a.clone()
    b[1,1,1023]=.1
    c=b.clone()
    c[1,1,1024]=.18
    assert job._recovered(a,b,c)==1
    c[1,1,0]=.001
    with pytest.raises(ArithmeticError):job._recovered(a,b,c)


@pytest.mark.parametrize("equal,expected",[(True,5.),(False,7.5)])
def test_stratum_weights(equal,expected):
    g={"a":[0.],"b":[10.]*3}
    result=scores._measure(g,equal,{})
    assert result["n"]==4 and result["mean"]==result["lower"]==result["upper"]==expected
    assert result["worst"]==0. and result["wins"]==3
    assert scores._measure({"a":[],"b":[10.]},equal,{})["mean"] is None


def passing():
    d={tag:{k:dict(n=24,mean=.011,lower=.001,worst=0.) for k in scores.KEYS}
       for tag in ("fixed_vs_released","fixed_vs_inward")}
    d["fixed_vs_released"]["drums"]["mean"]=0.
    assert all(scores.decision(d,6,100).values())
    return d


@pytest.mark.parametrize("tag,metric,key,value,criterion",[
    ("released","four_stems","mean",.0099,"gain"),("released","four_stems","lower",0.,"gain"),
    ("released","drums","mean",1.e-9,"stems"),("released","bass","mean",-.001,"stems"),
    ("released","vocals","mean",-.001,"stems"),("released","other","mean",-.001,"stems"),
    ("inward","four_stems","mean",-.00101,"retention"),("inward","four_stems","lower",-.00301,"retention"),
    ("inward","bass","mean",-.00301,"distribution"),("inward","other","worst",-.05001,"distribution"),
    ("inward","vocals","worst",-.051,"distribution"),("released","other_absent","worst",-2.e-9,"physical"),
    ("inward","drums_solo","n",19,"coverage"),("released","four_stems","n",19,"coverage")])
def test_every_decision_boundary(tag,metric,key,value,criterion):
    d=passing()
    d["fixed_vs_"+tag][metric][key]=value
    assert not scores.decision(d,6,100)[criterion]


def test_strict_fraction_of_changed_blocks():
    d=passing()
    assert not scores.decision(d,5,100)["changed"] and not scores.decision(d,0,0)["changed"]


def test_two_cuts_and_independent_role_checks():
    def artist(i):
        clips=[]
        for offset in [128,4096]:
            v={k:row() for k in scores.KINDS}
            v["natural"]["errors"]["fixed"]=[1.,.98,.98,.98]
            v["natural"]["hashes"]["fixed"]="3"*64
            v["natural"]["errors"]["unrepaired"]=[1.,.98,.98,.98]
            v["natural"]["hashes"]["unrepaired"]="3"*64
            clips.append(dict(offset=offset,views=v))
        return dict(item=dict(root=str(i%2),offsets=[128,4096]),cuts=clips)
    artists=[artist(i) for i in range(24)]
    report=scores.panel(artists,True)
    assert report["qualifies"] and report["physical_inputs"]==432
    m=report["metrics"]["fixed_vs_released"]
    assert m["four_stems"]["mean"]==pytest.approx(7.5*np.log10((1.+1e-8)/(.98+1e-8)))
    assert m["drums"]["worst"]==0. and report["losses"]["fixed"]==0
    artists[0]["cuts"][0]["views"].pop("drums_absent")
    with pytest.raises(ValueError):scores.panel(artists,True)
    artists[0]["cuts"].pop()
    with pytest.raises(ValueError):scores.panel(artists,True)


@pytest.mark.parametrize("key,value",[("schema","unknown"),("score_device","cpu"),("fit_device","cpu"),
                                      ("seed",0),("optimizer_updates",1),("analytic_fits",1),
                                      ("optimizer_updates",False),("analytic_fits",False),("objective",{})])
def test_plan_is_checked_before_gpu_use(tmp_path,key,value):
    p=dict(schema=scores.SCHEMA,score_device="cuda",fit_device=None,objective=scores.RULE,
           seed=scores.SEED,optimizer_updates=0,analytic_fits=0)
    p[key]=value
    source=tmp_path/"method.json"
    source.write_text(json.dumps(p))
    with pytest.raises(ValueError):job.validate(p,source,job.sha(source))


def test_no_execution_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    with pytest.raises(RuntimeError):job.require_cuda({"gpu_uuid":"hidden"})
    with pytest.raises(RuntimeError):job.require_cuda({"identity_check_only":True})
    with pytest.raises(ValueError):scores.summarize({})
