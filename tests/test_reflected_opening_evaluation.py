"""Evidence must preserve earlier leading-silence failures as well as successful controls."""
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from stemgenrt import reflected_opening_evaluation as ev


def view():
    return dict(common_sha256="c"*64, initial_zeros=0, original_control_sha256="b"*64, silence_peak=.001,
                exact_residual=True, same_suffix=True, prefix={name:{"output_sha256":"d"*64} for name in ev.warm.SYSTEMS},
                intervals={name:dict(frames=b-a, mix_energy=10., target_energy=[1.,2.,3.,4.],
                           errors={arm:[float(i+1)]*4 for i,arm in enumerate(ev.warm.SYSTEMS)})
                           for name,(a,b) in ev.lead.INTERVALS.items()})


def native():
    cases={};records={};controls={}
    for i in ev.RULE["native_clips"]:
        cases[i]={}
        for kind in ev.RULE["native_kinds"]:
            cases[i][kind]=view()
            for arm in ev.RULE["native_systems"]:
                key=f"{i:03d}/{kind}/{arm}"
                doc=dict(samples=8*(ev.warm.LENGTHS[arm]+ev.lead.TAIL),outside=10362 if key=="000/natural/silence" else 0,
                         peak=.001,cuda_sha256="d"*64,native_sha256="f"*64)
                records[key]=doc
                if arm!="mirror":
                    controls[key]=doc.copy()
    return records,cases,controls


def test_registered_primary_and_original_criteria():
    assert ev.RULE["systems"]==["recorded","silence","restart","short","mirror","loop","reverse","short_reverse"]
    assert ev.RULE["primary"]=="mirror" and ev.RULE["baseline"]=="restart"
    assert ev.RULE["matched_predictions"]==4*9*140
    assert ev.RULE["native_values"]==37945344+8*12*153600
    assert ev.RULE["score_device"]=="cuda" and ev.RULE["fit_device"] is None
    assert ev.RULE["score_floor_fraction"]==ev.previous.RULE["score_floor_fraction"]
    assert ev.RULE["draws"]==ev.previous.RULE["draws"] and ev.RULE["seed"]==ev.previous.RULE["seed"]
    assert ev.RULE["minimum_stereo_power"]==ev.previous.RULE["minimum_stereo_power"]


@pytest.mark.parametrize("arm",ev.warm.CONTROLS)
@pytest.mark.parametrize("interval",ev.lead.INTERVALS)
@pytest.mark.parametrize("role",range(4))
def test_all_archived_errors_matched(arm,interval,role):
    old=view();trial=deepcopy(old)
    assert ev.matched_history(trial,old)==4
    trial["intervals"][interval]["errors"][arm][role]+=.000001
    with pytest.raises(ArithmeticError):
        ev.matched_history(trial,old)


@pytest.mark.parametrize("field",["common_sha256","initial_zeros","original_control_sha256","silence_peak"])
def test_archived_alignment(field):
    a=view()
    with pytest.raises(ArithmeticError):
        ev.matched_history(a|{field:None},a)


@pytest.mark.parametrize("arm",ev.warm.CONTROLS)
def test_preserve_output_hashes(arm):
    a=view();previous=deepcopy(a)
    previous["prefix"][arm]["output_sha256"]="0"*64
    with pytest.raises(ArithmeticError):
        ev.matched_history(a,previous)


@pytest.mark.parametrize("name",["exact_residual","same_suffix"])
def test_alignment_flags(name):
    a=view()
    with pytest.raises(ValueError):
        ev.matched_history(a,a|{name:False})


@pytest.mark.parametrize("i",ev.RULE["native_clips"])
@pytest.mark.parametrize("kind",ev.RULE["native_kinds"])
@pytest.mark.parametrize("arm",ev.RULE["native_systems"])
def test_native_membership_and_alignment(i,kind,arm):
    records,cases,original=native()
    key=f"{i:03d}/{kind}/{arm}"
    record=records.pop(key)
    with pytest.raises(ArithmeticError):
        ev.native_summary(records,cases,original)
    records[key]=record
    cases[i][kind]["prefix"][arm]["output_sha256"]="7"*64
    with pytest.raises(ValueError):
        ev.native_summary(records,cases,original)


@pytest.mark.parametrize("field,bad",[("samples",12),("peak",-1.),("peak",float("nan")),("outside",True),
                                      ("outside",-1),("outside",2000000),("native_sha256","h"*64),("cuda_sha256","c"*63)])
def test_bad_native_data(field,bad):
    records,cases,original=native()
    records["000/natural/mirror"][field]=bad
    with pytest.raises(ValueError):
        ev.native_summary(records,cases,original)


def test_preserve_control_failure_and_report_new_ones():
    records,cases,original=native()
    result=ev.native_summary(records,cases,original)
    assert result["outside"]==10362 and result["passed"] and result["new_outside"]==0
    assert result["matched"]==36 and result["samples"]==52690944
    records["092/bass_solo/mirror"]["outside"]=1
    result=ev.native_summary(records,cases,original)
    assert result["outside"]==10363 and not result["passed"] and result["new_outside"]==1
    records["000/natural/silence"]["outside"]=0
    with pytest.raises(ArithmeticError):
        ev.native_summary(records,cases,original)
    original["000/natural/silence"]["outside"]=0
    with pytest.raises(ArithmeticError):
        ev.native_summary(records,cases,original)


def test_no_cpu_fallback(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES","")
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    with pytest.raises(RuntimeError,match="unavailable"):
        ev.measure(dict(gpu_uuid="GPU-0000"),"natural",{}, {}, None, {})
    with pytest.raises(RuntimeError,match="identity"):
        ev.measure(dict(identity_check_only=True),"natural",{}, {}, None, {})


@pytest.mark.parametrize("key",["schema","objective","fit_device","score_device","optimizer_updates","analytic_fits",
                                "silence_plan","silence_result","reflected_protocol","input_bindings","source_bindings"])
def test_changed_protocol_is_refused(monkeypatch,key):
    p=dict(schema=ev.metrics.SCHEMA,objective=ev.RULE,fit_device=None,score_device="cuda",optimizer_updates=0,analytic_fits=0,
           silence_plan={"sha256":ev.metrics.PREVIOUS},silence_result={"sha256":ev.metrics.RESULT},
           reflected_protocol={"sha256":ev.metrics.PROTOCOL},input_bindings={"file":"valid"},source_bindings={"other":"valid"})
    p[key]={"sha256":"invalid"} if key in ("silence_plan","silence_result","reflected_protocol") else (
        {} if key.endswith("_bindings") else "invalid")
    monkeypatch.setattr(ev,"read",lambda path:p)
    monkeypatch.setattr(ev,"sha",lambda path:"checked")
    with pytest.raises(ValueError,match="Changed reflected"):
        ev.validate(p,Path("plan"),"checked")
