"""Known error changes for inactive clips, spill, onset costs and controls."""
from copy import deepcopy
import math
import numpy as np
import pytest

from stemgenrt import leading_silence as lead
from stemgenrt import leading_silence_metrics as study
from stemgenrt import leading_silence_evaluation as evaluate


def measurements(n):
    records = {}
    for kind in study.KINDS:
        target = [8.]*4
        if kind!="natural":
            j = study.ROLES.index(kind.split("_")[0])
            if kind.endswith("_solo"):
                target=[0.]*4
                target[j]=8.
            else:
                target[j]=0.
        losses = {k:[.5]*4 for k in lead.SYSTEMS}
        losses["restart"] = [.25]*4
        records[kind] = dict(frames=n, mix_energy=8.,target_energy=target, errors=losses)
    return records


def complete():
    at = {k:measurements(b-a) for k,(a,b) in lead.INTERVALS.items()}
    trial = {kind:dict(intervals={key:q[kind] for key,q in at.items()},same_suffix=True,exact_residual=True)
             for kind in study.KINDS}
    groups = ["commercial_training"]*32 + ["moisesdb_train"]*14 + ["musdb18hq_train"]*24
    clips = [dict(root=g,id=str(i),artist=str(i),offset=t*lead.WIDTH,frames=lead.WIDTH*2)
             for i,g in enumerate(groups) for t in range(2)]
    return clips, [trial]*140


def test_all_splits_and_positive_gain():
    summary = study.summarize(*complete())
    for panel,count in (("commercial",32),("studio",38)):
        item=summary[panel]
        assert item["passed"] and all(item["checks"].values())
        for key in study.COMPARISONS:
            for stage in lead.INTERVALS:
                scores=item["comparisons"][key][stage]
                assert set(scores)==set(study.METRICS)
                for score in scores.values():
                    assert score["n"]==count
                    if key=="restart":
                        assert score["wins"]==count
                        assert score["mean"]==pytest.approx(10.*math.log10(2.),abs=2.e-6)
                        assert score["ci95"][0]==pytest.approx(score["mean"])
                    else:
                        assert score["mean"]==0 and score["ci95"] is None


@pytest.mark.parametrize("edit",["count","artist","placement","duration","group","frames","missing","residual",
                                "suffix","interval","solo","absent","nan","negative","no_arm","extra_arm","bad_stem"])
def test_incomplete_measurements_fail(edit):
    clips,views=complete()
    first=views[0]
    x=first["other_solo"]["intervals"]["onset"]
    if edit=="count":views.pop()
    elif edit=="artist":clips[1]["artist"]="moved"
    elif edit=="placement":clips[1]["offset"]-=1
    elif edit=="duration":clips[0]["frames"]=1
    elif edit=="group":clips[0]["root"]="alternate"
    elif edit=="frames":x["frames"]+=1
    elif edit=="missing":first.pop("drums_absent")
    elif edit=="residual":first["natural"]["exact_residual"]=False
    elif edit=="suffix":first["bass_solo"]["same_suffix"]=False
    elif edit=="interval":first["natural"]["intervals"].pop("later")
    elif edit=="solo":x["target_energy"][1]=8.
    elif edit=="absent":first["bass_absent"]["intervals"]["later"]["target_energy"][1]=1.
    elif edit=="nan":x["target_energy"][3]=math.nan
    elif edit=="negative":x["mix_energy"]=-1.
    elif edit=="no_arm":x["errors"].pop("restart")
    elif edit=="extra_arm":x["errors"]["unnamed"]=[.25]*4
    else:x["errors"]["short"].pop()
    with pytest.raises(ValueError):
        study.summarize(clips,views)


@pytest.mark.parametrize("arm",study.COMPARISONS)
def test_two_excerpts_pooled_before_log(arm):
    a,b=measurements(4096),measurements(4096)
    a["other_solo"]["errors"][arm][1]=.01
    b["other_solo"]["errors"][arm][1]=1.99
    y=study.artist([a,b],arm)
    assert y["other_to_bass"]==pytest.approx(10.*math.log10((1.+16.e-8)/(2.+16.e-8)))
    assert y["other_to_bass"]<0.
    wrong=sum(sum(v["other_solo"]["errors"][arm][:3]) for v in (a,b))
    assert y["other_spill"]==pytest.approx(10.*math.log10((3.+16.e-8)/(wrong+16.e-8)))


@pytest.mark.parametrize("kind",study.KINDS)
def test_silence_excluded(kind):
    data=measurements(4096)
    data[kind]["mix_energy"]=0.
    result=study.artist([data,data],"restart")
    assert result["four_stems" if kind=="natural" else kind] is None
    if kind=="other_solo":
        assert all(result[k] is None for k in (*study.OFF_TARGET,"other_spill"))


@pytest.mark.parametrize("gain,active",[(0.,False),(.000009,False),(.00001,True),(.000011,True),(.05,True)])
def test_level_cutoff(gain,active):
    r=measurements(4096)
    r["other_solo"]["mix_energy"]=2*4096*gain
    y=study.artist([r,r],"restart")
    assert (y["other_to_bass"] is not None)==active


@pytest.mark.parametrize("edit",["base","count","gain","wins","confidence","wrong_stem","off_target","other",
                                "bass","stem","four","mute","worst","onset","middle"])
def test_every_gate_has_a_failure_case(edit):
    def stat():
        return dict(n=25,wins=15,mean=.50,worst=-.25,ci95=[.001,1.])
    q={key:{metric:stat() for metric in study.METRICS} for key in lead.INTERVALS}
    late=q["later"]
    main=late["other_to_bass"]
    if edit=="count":q["middle"]["bass_solo"]["n"]=19
    if edit=="gain":main["mean"]=.4999
    if edit=="wins":main["wins"]=14
    if edit=="confidence":main["ci95"][0]=0.
    if edit=="wrong_stem":late["other_to_vocals"]["mean"]=-.031
    if edit=="off_target":late["other_spill"]["mean"]=-.0001
    if edit=="other":late["other_solo"]["mean"]=-.0001
    if edit=="bass":late["bass_solo"]["mean"]=-.011
    if edit=="stem":late["bass"]["mean"]=-.011
    if edit=="four":late["four_stems"]["mean"]=-.006
    if edit=="mute":late["vocals_absent"]["mean"]=-.031
    if edit=="worst":late["drums_solo"]["worst"]=-.501
    if edit=="onset":q["onset"]["other"]["mean"]=-.031
    if edit=="middle":q["middle"]["other_to_bass"]["mean"]=-.031
    assert all(study.criteria(q).values())==(edit=="base")


@pytest.mark.parametrize("edit",["base","missing","different","peak","count","digest","hash","outside","negative"])
def test_unchanged_numerical_reference(edit):
    h="ae"*32
    cases={};paired={}
    for i in (0,64,92):
        cases[i]={}
        for kind in ("natural","other_solo","bass_solo","bass_absent"):
            cases[i][kind]=dict(prefix={name:dict(output_sha256=h) for name in study.PLAYBACK})
            for name in study.PLAYBACK:
                paired[f"{i:03d}/{kind}/{name}"]=dict(samples=8*(lead.LENGTHS[name]+lead.TAIL),
                        outside=0,peak=0.,native_sha256=h,cuda_sha256=h)
    q=paired["092/bass_solo/silence"]
    if edit=="base":
        assert evaluate.summarize_native(paired,cases)==dict(inputs=36,samples=37945344,peak=0.,outside=0)
        return
    if edit=="missing":paired.pop("000/natural/restart")
    if edit=="different":q["cuda_sha256"]="00"*32
    if edit=="peak":q["peak"]=np.inf
    if edit=="count":q["samples"]+=1
    if edit=="digest":q["native_sha256"]="00"
    if edit=="hash":q["native_sha256"]="zz"*32
    if edit=="outside":q["outside"]=1
    if edit=="negative":q["outside"]=-1
    with pytest.raises(ValueError):
        evaluate.summarize_native(paired,cases)


@pytest.mark.parametrize("edit",["none","hash","truth","mix","duration","loss","exact","old"])
def test_match_original(edit):
    data=measurements(31744)["natural"]
    q=dict(exact_residual=True,intervals={"later":data})
    p=deepcopy(data)
    p.update(exact_residual=True,source_sha256=dict(original="a"))
    p["errors"]["original"]=p["errors"].pop("recorded")
    if edit=="none":
        evaluate.matched_prior(q,p,"a")
        return
    if edit=="hash":p["source_sha256"]["original"]="b"
    if edit=="truth":p["target_energy"][0]+=.1
    if edit=="mix":data["mix_energy"]-=.1
    if edit=="duration":data["frames"]+=1
    if edit=="loss":p["errors"]["original"][3]+=.1
    if edit=="exact":q["exact_residual"]=False
    if edit=="old":p["exact_residual"]=False
    with pytest.raises(ArithmeticError):
        evaluate.matched_prior(q,p,"a")
