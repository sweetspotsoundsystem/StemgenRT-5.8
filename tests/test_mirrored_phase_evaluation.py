"""Physical interventions, paired statistics, eligibility and history checks."""
from copy import deepcopy
import math

import numpy as np
import pytest
import torch

from stemgenrt import mirrored_phase_evaluation as panel
from stemgenrt import mirrored_phase_metrics as metrics

ALL = metrics.SYSTEMS
RULE = metrics.RULE


def sample_clips():
    roots = ["commercial_training"] * 32 + ["moisesdb_train"] * 14 + ["musdb18hq_train"] * 24
    return [dict(root=root, artist=str(i), id=str(i), frames=307200, offset=offset)
            for i, root in enumerate(roots) for offset in (0, 153600)]


def measurement():
    return dict(frames=31744, mix_energy=10., target_energy=[1., 2., 3., 4.], exact_residual=True,
                errors={k:[.2, .4, .6, .8] for k in ALL}, source_sha256={k:"ef"*32 for k in ALL})


def pair():
    return [{key:measurement() for key in metrics.KINDS} for _ in range(2)]


def test_training_only_windows():
    rows = metrics.clip_schedule(sample_clips())
    assert [g for g, _ in rows].count("commercial")==32
    assert [i for _,indices in rows for i in indices]==list(range(140))
    assert [sample_clips()[i]["root"] for i in RULE["native_cases"]]==list(metrics.GROUPS)


@pytest.mark.parametrize("key,value", [("artist","11"), ("root","test"), ("root","musdb18hq_train"),
                                       ("offset",1), ("offset",-1), ("offset",.5), ("path","folder"),
                                       ("offset",True), ("id",""), ("frames",0)])
def test_invalid_clip(key,value):
    clips=sample_clips()
    clips[0][key]=value
    with pytest.raises(ValueError):
        metrics.clip_schedule(clips)


@pytest.mark.parametrize("mode", ["missing","interleaved","duplicate","other_domain","order"])
def test_catalogue_tampering(mode):
    clips=sample_clips()
    if mode=="missing":
        clips.pop()
    elif mode=="interleaved":
        clips[1],clips[2]=clips[2],clips[1]
    elif mode=="duplicate":
        clips[2:4]=deepcopy(clips[0:2])
    elif mode=="other_domain":
        clips[2]["root"]=clips[3]["root"]="heldout"
    elif mode=="order":
        clips[:2],clips[-2:]=clips[-2:],clips[:2]
    with pytest.raises(ValueError):
        metrics.clip_schedule(clips)


@pytest.mark.parametrize("kind", metrics.KINDS)
def test_physical_stereo(kind):
    media = {role:torch.full((2, panel.WIDTH),float(2**i)) for i,role in enumerate(metrics.ROLES)}
    media["mixture"]=sum(media.values())
    dry,truth=panel.physical(media,kind)
    torch.testing.assert_close(dry,truth.sum(0),rtol=0,atol=0)
    if kind!="natural":
        role,mode=kind.split("_")
        isolated=dry if mode=="solo" else media["mixture"]-dry
        assert torch.equal(isolated,media[role])
        for j,key in enumerate(metrics.ROLES):
            if (key==role)==(mode=="solo"):
                assert torch.equal(truth[j],media[key])
            else:
                assert not truth[j].any()


def test_wrong_physical_input():
    with pytest.raises(ValueError):
        panel.physical({},"vocal")
    with pytest.raises(ValueError):
        panel.physical({k:torch.zeros(2,2) for k in metrics.ROLES},"natural")


@pytest.mark.parametrize("n", [1, 125, 1024, 3187, 32771])
def test_reference_reverse_is_separate_from_rotations(n):
    x=np.random.default_rng(n).normal(size=(2,n)).astype("f")
    waveforms=[]
    def sep(w):
        y=np.zeros((4,*w.shape), np.float32)
        y[2]=w*np.arange(w.shape[-1],dtype="f")/w.shape[-1]
        y[3]=w-y[2]
        return y
    def renders(data):
        waveforms.append([w.copy() for w in data])
        return [sep(w) for w in data]
    results,reversed_output=panel.augmented(x,renders)
    assert list(map(len,waveforms))==[4,4]
    np.testing.assert_array_equal(x[:,::-1],waveforms[0][3])
    single, released, reverse=panel.backwards.members(x,sep)
    np.testing.assert_array_equal(single,results["original"])
    np.testing.assert_array_equal(released,results["released"])
    np.testing.assert_array_equal(reverse,reversed_output)
    np.testing.assert_array_equal(panel.phase.render(x,sep),results["mixed"])
    y=panel.add_backward(x,results,reverse,np.zeros((3,3)))
    np.testing.assert_array_equal(y["inward"],released)
    assert tuple(y)==ALL


def test_bad_reference():
    zero=np.zeros((2,512),np.float32)
    with pytest.raises(ValueError):
        panel.augmented(zero, lambda waves: [])
    with pytest.raises(ValueError):
        panel.add_backward(zero,{"original":zero,"released":zero},zero,torch.zeros(3,3))


def test_pool_then_measure_and_absent_eligibility():
    a,b=pair()
    a["natural"]["errors"]["mixed"][0]=.01
    b["natural"]["errors"]["mixed"][0]=1.0
    for v in a,b:
        v["bass_absent"]["target_energy"][1]=0
        v["vocals_solo"]["mix_energy"]=0.
    score=metrics.artist_scores([a,b],"mixed","released")
    direct=10*math.log10((.4+2.e-7)/(1.01+2.e-7))
    assert score["drums"]==pytest.approx(direct)
    assert score["four_stems"]==pytest.approx(direct/4)
    assert score["bass_absent"]==0.
    assert score["vocals_solo"] is None


@pytest.mark.parametrize("index", range(4))
def test_missing_natural_stem(index):
    data=pair()
    for x in data:
        x["natural"]["target_energy"][index]=9.9e-5
    v=metrics.artist_scores(data,"mixed","released")
    assert v["four_stems"] is None and v[metrics.ROLES[index]] is None


@pytest.mark.parametrize("kind",["arms","shape","hash","peak","sources","frames","residual","nan","zero"])
def test_bad_measurement(kind):
    x=measurement()
    if kind=="arms":
        x["errors"].pop("rotated")
    elif kind=="shape":
        x["errors"]["mixed"].pop()
    elif kind=="hash":
        x["source_sha256"]["released"]="n"*64
    elif kind=="peak":
        x["errors"]["mixed"][0]=-1.
    elif kind=="sources":
        x["target_energy"].append(0)
    elif kind=="frames":
        x["frames"]+=1
    elif kind=="residual":
        x["exact_residual"]=False
    elif kind=="nan":
        x["mix_energy"]=math.nan
    elif kind=="zero":
        x["source_sha256"].clear()
    with pytest.raises(ValueError):
        metrics.validate_measurement(x)


def required():
    good=dict(n=20,mean=.010,wins=12,worst=-.1,ci95=[.001,.015])
    return {"mixed_vs_released":{key:deepcopy(good) for key in metrics.METRICS},
            "mixed_vs_equal":{"four_stems":dict(good,mean=.005)}}


@pytest.mark.parametrize("name,pairkey,measure,column,x",[
    ("released","released","four_stems","mean",.0099),
    ("released","released","four_stems","ci95",[0.,1.]),
    ("equal","equal","four_stems","mean",.00499),
    ("equal","equal","four_stems","n",19),
    ("equal","equal","four_stems","ci95",[-.01,1.]),
    ("wins","released","four_stems","wins",11),
    ("stems","released","other","mean",-.011),
    ("stems","released","bass","n",19),
    ("exposures","released","vocals_absent","mean",-.031),
    ("exposures","released","bass_solo","worst",-.501),
    ("exposures","released","drums_solo","n",19)])
def test_decision_failures(name,pairkey,measure,column,x):
    data=required()
    assert all(metrics.criteria(data).values())
    data["mixed_vs_"+pairkey][measure][column]=x
    assert not metrics.criteria(data)[name]


def test_seeded_intervals_and_no_active_artists():
    got=metrics.stats([-1.,None,1.,0.])
    assert got==metrics.stats([-1.,1.,0.])
    assert got["n"]==3 and got["wins"]==1 and got["mean"]==0.
    assert got["ci95"]==[-1.,1.]
    assert metrics.stats([None])["mean"] is None
    with pytest.raises(ValueError):
        metrics.stats([float("inf")])


@pytest.mark.parametrize("key",["frames","target_energy","mix_energy","source_sha256","errors","additive"])
def test_history_must_be_identical(key):
    new=measurement()
    old=dict(frames=new["frames"],mix_energy=new["mix_energy"],target_energy=new["target_energy"])
    for k in ("source_sha256","errors"):
        old[k]={"original":new[k]["original"],"offset":new[k]["released"]}
    old["additive"]=dict(original=True,offset=True)
    panel.match_history(new,old)
    if key in old and isinstance(old[key],dict):
        old[key]["offset"]=None
    else:
        old[key]=None
    with pytest.raises(ArithmeticError):
        panel.match_history(new,old)


def test_native_comparison_uses_cuda_denominator():
    on_gpu=np.array([0., 1., -1., -2.],np.float32)
    host=on_gpu+np.array([2.1e-5,2.e-4,-2.3e-4,4.e-4],np.float32)
    report=panel.compare(host,on_gpu)
    assert report["outside"]==2 and report["samples"]==4
    assert report["peak"]==float(np.abs(host.astype("d")-on_gpu).max())
    with pytest.raises(ValueError):
        panel.compare(host,on_gpu.astype("d"))
    with pytest.raises(ArithmeticError):
        panel.compare(host,on_gpu*np.nan)


@pytest.mark.parametrize("bad",["missing","arm","samples","negative","too_many","below","nan","hash","flag"])
def test_complete_native_comparison(bad):
    one=dict(samples=8*153600,peak=.003,outside=1,cuda_sha256="e2"*32,native_sha256="2a"*32)
    record={f"{i:03d}/{k}":{a:dict(one) for a in ALL} for i in RULE["native_cases"] for k in RULE["native_inputs"]}
    tallies=panel.summarize_native(record)
    assert all(r["outside"]==9 and r["samples"]==11059200 for r in tallies.values())
    first=record["000/natural"]
    if bad=="missing":
        record.pop("064/vocals_solo")
    elif bad=="arm":
        first.pop("mixed")
    else:
        key,value={"samples":("samples",1), "negative":("outside",-1), "too_many":("outside",123456789),
                   "below":("peak",0.), "nan":("peak",np.nan), "hash":("cuda_sha256","00"),"flag":("outside",True)}[bad]
        first["mixed"][key]=value
    with pytest.raises(ValueError):
        panel.summarize_native(record)


def test_complete_reduction_and_refusal_on_incomplete_panel():
    baseline=pair()
    records=[baseline[i%2] for i in range(140)]
    with pytest.raises(ValueError):
        metrics.summarize(sample_clips(),records[:-1])
    for kind in metrics.KINDS:
        for row in baseline:
            row[kind]["errors"]["mixed"]=[v*.98 for v in row[kind]["errors"]["mixed"]]
    result=metrics.summarize(sample_clips(),records)
    for name,artists in (("commercial",32),("studio",38)):
        domain=result[name]
        assert domain["passed"] and domain["artists"]==artists
        p=domain["comparisons"]["mixed_vs_released"]["four_stems"]
        assert p["n"]==p["wins"]==artists and .08 < p["mean"] < .09
    del baseline[0]["bass_absent"]
    with pytest.raises(ValueError):
        metrics.summarize(sample_clips(),records)
