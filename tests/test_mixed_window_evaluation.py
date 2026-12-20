"""A successful numerical check cannot by itself accept an acoustic proposal."""
from collections import defaultdict
from copy import deepcopy

import numpy as np
import pytest
import torch

from stemgenrt import mixed_window_evaluation as audit


def groups():
    sample = defaultdict(list)
    sample["combined"] = [.003]*6
    sample["long"] = [.004]*6
    for name in audit.ROLES:
        sample[name] = [.002]*6
    for name in audit.ROLES[:2]:
        sample[name+"_absent"] = [1.e-5]*9
        for metric in ("attack","level","long_seam","short_seam"):
            sample[name+"_"+metric] = [0.]*6
    return sample


def test_only_controlled_numerical_success_allows_a_separate_pilot(tmp_path):
    missing = tmp_path/"wrong"
    missing.write_text("{}")
    with pytest.raises(ValueError, match="Changed pilot"):
        audit.validated(missing, "0"*64, missing, "1"*64)


def test_an_empty_catalogue_cannot_pass():
    result = audit.decision({})
    assert not result["passed"] and not any(result["criteria"].values())
    assert audit.decision(groups())["passed"]


@pytest.mark.parametrize(("name","values","criterion"),[
    ("combined",[.01]*5,"active_gain"),
    ("combined",[.0005]*6,"active_gain"),
    ("combined",[-.011]+[.008]*5,"active_gain"),
    ("combined",[.0012]*6,"retained"),
    ("long",[-.02]*6,"retained"),
    ("combined",[0.]*3+[.01]*3,"wins"),
    ("other",[-.011]*6,"stems"),
    ("vocals",[],"stems"),
    ("bass_level",[0.]*2,"attacks"),
    ("drums_attack",[-.11]*6,"attacks"),
    ("bass_level",[-.51]+[.25]*5,"attacks"),
    ("drums_short_seam",[-.11]*6,"seams"),
    ("bass_long_seam",[-.51]+[.4]*5,"seams"),
    ("drums_absent",[-.01]+[.5]*5,"mutes"),
    ("bass_absent",[],"mutes"),
])
def test_each_registered_check_can_veto_the_proposal(name,values,criterion):
    sample = groups()
    sample[name] = values
    decision = audit.decision(sample)
    assert not decision["criteria"][criterion] and not decision["passed"]


def test_one_positive_hit_and_final_incomplete_hit_have_different_support():
    x = np.zeros((2,512*16))
    x[:,512*7:512*9] = .3
    x[:,-512:] = 1.
    assert audit.attack(x,1.) == 7*512
    x[:,512*7:512*9] = 0.
    assert audit.attack(x,1.) is None


@pytest.mark.parametrize("mode", ["low_power","silence","steady","too_short","silent_mix"])
def test_reference_attack_requires_a_real_level_rise(mode):
    x = np.zeros((2,512*16))
    x[:,512*8:] = 1.
    energy = 1024.
    if mode == "low_power":
        x *= 1e-6
    elif mode == "silence":
        x *= 0.
    elif mode == "steady":
        x[:] = 1.
    elif mode == "too_short":
        x = x[:,:5*512]
    else:
        energy = 0.
    assert audit.attack(x,energy) is None


def test_attack_selection_uses_only_ground_truth_and_lower_errors_are_positive():
    n = audit.controls.WIDTH
    truth = np.full((4,2,n),.12)
    truth[0,:,:512*6] = 0.
    truth[1,:,:512*80] = 0.
    mix = truth.sum(axis=0).astype(np.float32)
    arms = {k:(truth*.6).astype(np.float32) for k in audit.SYSTEMS}
    arms["combined"] = (truth*.8).astype(np.float32)
    report = audit.quality(mix,truth,arms,True)
    assert report["attacks"]["bass"]["sample"]==512*80
    assert report["attacks"]["drums"]["sample"]==512*6
    assert report["seams"]["bass_short"]["samples"] == 127
    assert report["seams"]["bass_long"]["samples"] == 1
    collected = defaultdict(list)
    audit.collect(report, "natural", collected)
    assert collected["bass_attack"][0]>0 and collected["bass_level"][0]>0
    assert collected["combined"][0]>0 and collected["long"][0]==0
    report["target_energy"][3] = 0.
    audit.collect(report,"natural",collected)
    assert len(collected["combined"])==1 and len(collected["drums_level"])==2


@pytest.mark.parametrize("kind",audit.controls.KINDS[1:])
def test_reject_each_increased_control_error_on_an_intervention(kind):
    j = audit.ROLES.index(kind.split("_")[0])
    scores = dict(mix_energy=1., target_energy=[.5]*4, errors={k:[1.]*4 for k in audit.SYSTEMS})
    scores["errors"]["combined"][j] += .02
    with pytest.raises(ArithmeticError,match="increased"):
        audit.collect(scores,kind,defaultdict(list))


@pytest.mark.parametrize("stem", [0,1])
def test_local_mutes_checked_against_the_stricter_short_baseline(stem):
    scores = dict(mix_energy=1., target_energy=[0.]*4, errors={k:[1.]*4 for k in audit.SYSTEMS})
    scores["errors"]["short"][stem] = .4
    with pytest.raises(ArithmeticError,match="increased"):
        audit.collect(scores,audit.ROLES[stem]+"_absent",defaultdict(list))


def candidates():
    n = audit.controls.WIDTH
    generator = torch.Generator().manual_seed(497)
    dry = torch.randn(2,n,generator=generator)*.1
    def close(x):
        return torch.cat((x,(dry-((x[0]+x[1])+x[2])).unsqueeze(0)))
    x = torch.randn(3,2,n,generator=generator)*.1
    controls = dict(released=close(x), short=close(.5*x), long=close(.36*x))
    return dry.numpy(),{k:v.numpy() for k,v in controls.items()}


def test_probe_and_frozen_comparison_reduce_strided_audio_identically():
    rng = np.random.default_rng(912)
    width = audit.controls.WIDTH
    truth = rng.normal(size=(4,2,3*width))[...,width:-width]
    dry = truth.sum(0).astype(np.float32)
    _, arms = candidates()
    arms["raw"] = arms["long"].copy()
    for y in arms.values():
        y[3] = dry-((y[0]+y[1])+y[2])
    ref = audit.original.measurements(dry,truth,arms,{})
    stats = audit.quality(dry,truth,arms|{"combined":arms["short"]},True)
    for name in ("mix_energy","target_energy"):
        assert ref[name] == stats[name]
    for key in ("long","short","released"):
        assert stats["errors"][key]==ref["arms"][key]["errors"]


def test_one_case_covers_both_long_regions_and_all_128_short_intervals():
    dry,arms = candidates()
    truth = arms["short"].astype(np.float64)
    y,proof = audit.process(dry,truth,arms,True,"cpu")
    assert proof["matched_endpoints"] == 4 and proof["guard"]["regions"]==2
    assert proof["guard"]["global_inequalities"] == 16
    assert proof["guard"]["rhythm_inequalities"] == 256
    assert audit.compare(y,y)==dict(peak=0.,samples=1048576,outside=0)


@pytest.mark.parametrize("error", ["counts","residual","boundary","local"])
def test_independent_constraints_detect_damage(error):
    dry,arms = candidates()
    short = arms["short"]
    y = short.copy()
    counts = dict(regions=2,short_blocks=128,global_inequalities=16,rhythm_inequalities=256,
                  rounded_fallbacks=0,changed_regions=0,violations=0)
    if error=="counts":
        counts["changed_regions"]=3
    elif error=="residual":
        y[-1,0,5]+=1.
    elif error=="boundary":
        y[1,0,-1]*=.1
    else:
        y[0,:,4096:5120]*=1.02
    if error in ("boundary","local"):
        y[3]=dry-((y[0]+y[1])+y[2])
    with pytest.raises(ArithmeticError):
        audit.physical(dry,arms["released"],short,y,counts)


def test_native_tolerance_uses_gpu_as_the_reference_and_both_channels():
    gpu = np.zeros(audit.controls.SHAPE, np.float32)
    gpu[1,0,0]=1.
    y = gpu.copy()
    y[1,0,0] += .00018
    y[-1,-1,-1] = .000021
    assert audit.compare(y,gpu)["outside"] == 1
    assert audit.compare(y,gpu)["samples"] == 1048576
    y[0,0,0] = np.nan
    with pytest.raises(ValueError,match="nonfinite"):
        audit.compare(y,gpu)


def example():
    n = audit.controls.WIDTH
    estimates = {k:dict(errors=[1.]*4) for k in audit.SYSTEMS}
    prior = dict(arms=estimates, mix_energy=1., target_energy=[1.]*4)
    measurement = dict(guard=dict(regions=2,short_blocks=128,global_inequalities=16,rhythm_inequalities=256,
                      rounded_fallbacks=1,changed_regions=1,violations=0),matched_endpoints=4,hash="e"*64,
                      metrics=dict(errors={k:[1.]*4 for k in audit.SYSTEMS},mix_energy=1.,target_energy=[1.]*4))
    expected = dict(key="studio/000/bass_absent.json", plan_sha256="0"*64, exact_residual=True)
    doc = expected | dict(native=measurement,cuda=deepcopy(measurement),
                          comparison=dict(peak=0.,samples=n*8,outside=0))
    return expected,doc,prior


@pytest.mark.parametrize("fault",["controls","identity","samples","errors","target","bounds","tolerance"])
def test_recovery_checks_frozen_measurements_and_metadata(fault):
    expected,doc,ref = example()
    assert audit.audit_row(doc,expected,{"cuda":ref},ref) == doc
    if fault=="identity":
        doc["plan_sha256"]="e"*64
    elif fault=="controls":
        doc["native"]["metrics"]["errors"]["released"][0] = .2
    elif fault=="samples":
        doc["comparison"]["samples"] = 0
    elif fault=="target":
        doc["cuda"]["metrics"]["target_energy"][1] = 0.
    elif fault=="bounds":
        doc["cuda"]["guard"]["short_blocks"] = 20
    elif fault=="tolerance":
        doc["comparison"]["outside"] = -1
    else:
        doc["cuda"]["metrics"]["errors"]["combined"][3] = float("inf")
    with pytest.raises((ArithmeticError,ValueError)):
        audit.audit_row(doc,expected,{"cuda":ref},ref)
