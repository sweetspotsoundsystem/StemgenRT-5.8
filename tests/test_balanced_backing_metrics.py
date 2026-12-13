"""Check the fixed passage, paired-artist and native decisions."""
from copy import deepcopy
import math
import numpy as np
import pytest

from stemgenrt import balanced_backing as cue
from stemgenrt import balanced_backing_metrics as study
from stemgenrt import balanced_backing_evaluation as job


def measurement(kind):
    target = [2.]*4
    if kind!="natural":
        role,mode = kind.split("_")
        j = study.ROLES.index(role)
        if mode=="solo":
            target = [0.]*4
            target[j] = 10.
        else:
            target[j] = 0.
    errors = {}
    for k in cue.SYSTEMS:
        errors[k] = [.1,.01,.03,.1]
        if kind=="other_solo":
            errors[k][1] = 1.5 if k=="original" else .8
            errors[k][3] = 2. if k=="original" else 1.5
    return dict(frames=study.FRAMES,target_energy=target,mix_energy=10.,errors=errors,gain=1.1,
                exact_residual=True,unchanged_drums_vocals=True,hints={k:1. for k in study.HINTS})


def complete():
    groups = ["commercial_training"]*32+["moisesdb_train"]*14+["musdb18hq_train"]*24
    clips = [dict(root=g,id=str(i),artist=str(i),offset=t*cue.WIDTH,frames=cue.WIDTH*2)
             for i,g in enumerate(groups) for t in range(2)]
    return clips,[{k:measurement(k) for k in study.KINDS} for _ in clips]


def test_matches_two_domains():
    result = study.summarize(*complete())
    for domain,n in (("commercial",32),("studio",38)):
        data = result[domain]
        assert data["passed"] and all(data["checks"].values())
        assert data["passages"]["other"]==data["passages"]["bass"]==2*n
        assert data["passages"]["large"]==2*n and data["passages"]["by_system"]["half"]["large"]==0
        assert set(data["passages"]["auc"].values())=={.5}
        for k in study.COMPARISONS:
            metrics = data["comparisons"][k]
            assert set(metrics)==set(study.METRICS)
            assert all(m["n"]==n for m in metrics.values())
            assert metrics["four_stems"]["mean"]==0.
            score = metrics["other_to_bass"]
            assert score["wins"]==n
            assert (score["ci95"] is not None)==(k==cue.PRIMARY)
            assert math.isclose(score["mean"],10.*math.log10((1.5+1.e-7)/(.8+1.e-7)))


@pytest.mark.parametrize("edit",["mean","wins","ci","bass","other","natural","pooled","new","large","guard",
                                 "spill","bass_loss","added","missing","drums","rare","pooled_bass"])
def test_one_failure_is_enough(edit):
    scores = {k:dict(n=20,wins=20,mean=.6,worst=.1,ci95=[.01,.7]) for k in study.METRICS}
    example = {k:measurement(k) for k in study.KINDS}
    levels = study.passage([example])
    assert all(study.criteria(scores,levels).values())
    arm = levels["by_system"]["half"]
    if edit=="mean":scores["other_to_bass"]["mean"] = .499
    if edit=="wins":scores["other_to_bass"]["wins"] = 11
    if edit=="ci":scores["other_to_bass"]["ci95"][0] = 0.
    if edit=="bass":scores["bass_solo"]["mean"] = -.011
    if edit=="other":scores["other_solo"]["mean"] = -.001
    if edit=="natural":scores["four_stems"]["mean"] = -.006
    if edit=="pooled":arm["pooled"] = 0.
    if edit=="new":arm["new_large"] = 1
    if edit=="large":arm["large_pooled"] = -.01
    if edit=="guard":scores["bass_absent"]["worst"] = -.51
    if edit=="spill":scores["other_spill"]["mean"] = -.001
    if edit=="bass_loss":scores["bass"]["mean"] = -.011
    if edit=="added":arm["new_bass_large"] = 1
    if edit=="missing":scores["other_to_bass"]["n"] = 19
    if edit=="drums":scores["drums_absent"]["mean"] = -.031
    if edit=="rare":scores["vocals_solo"]["n"] = 1
    if edit=="pooled_bass":arm["bass_pooled"] = -.011
    assert not all(study.criteria(scores,levels).values())


@pytest.mark.parametrize("kind",study.KINDS)
@pytest.mark.parametrize("which",["protected","energy","identity","missing","frame"])
def test_measurement_invalid(kind,which):
    q = measurement(kind)
    study.validate(kind,q)
    if which=="protected":q["errors"]["diffuse"][2] = .1
    if which=="energy":q["hints"]["odd_beat"] = float("nan")
    if which=="identity":q["unchanged_drums_vocals"] = False
    if which=="missing":del q["errors"]["reference"]
    if which=="frame":q["frames"] += 1
    with pytest.raises(ValueError):
        study.validate(kind,q)


@pytest.mark.parametrize("kind",study.KINDS[1:])
def test_reference_intervention(kind):
    q = measurement(kind)
    j = study.ROLES.index(kind.split("_")[0])
    q["target_energy"][j] = .5
    with pytest.raises(ValueError):
        study.validate(kind,q)


@pytest.mark.parametrize("a,b,p",[([],[],None),([1.],[0.],1.),([1.],[1.],.5),([0.,1.],[1.,2.],.125),
                                   ([3.,4.],[0.,5.],.5),([0.],[1.],0.)])
def test_warning_ranking(a,b,p):
    assert study.auc(a,b)==p


def test_activity_restriction_and_unseen_problems():
    panel = [{k:measurement(k) for k in study.KINDS} for _ in range(5)]
    floor = study.FRAMES*2*1.e-5
    for k in ("other_solo","bass_solo"):
        panel[0][k]["mix_energy"] = 0.
        panel[1][k]["mix_energy"] = np.nextafter(floor,0.)
        panel[2][k]["mix_energy"] = floor
        panel[3][k]["errors"]["original"][1] = 1.
        panel[3][k]["errors"]["half"][1] = 1.01
    x = study.passage(panel)
    assert x["other"]==x["bass"]==3 and x["large"]==2
    assert x["by_system"]["half"]["new_large"]==1
    assert x["by_system"]["half"]["new_bass_large"]==1
    empty = study.passage(panel[:2])
    assert empty["other"]==empty["bass"]==0
    assert empty["by_system"]["half"]["pooled"] is None and all(v is None for v in empty["auc"].values())


@pytest.mark.parametrize("arm",study.COMPARISONS)
def test_pool_before_log(arm):
    trials = [{k:measurement(k) for k in study.KINDS} for _ in range(2)]
    trials[0]["other_solo"]["errors"][arm][1] = 1.e-8
    trials[1]["other_solo"]["errors"][arm][1] = 5.
    result = study.artist(trials,arm)
    expected = 10.*math.log10((3.+2.e-7)/(5.+1.e-8+2.e-7))
    assert math.isclose(result["other_to_bass"],expected)
    trials[0]["other_solo"]["mix_energy"] = trials[1]["other_solo"]["mix_energy"] = 0.
    assert study.artist(trials,arm)["other_to_bass"] is None


@pytest.mark.parametrize("edit",["sha","outside","samples","peak","native","missing","extra"])
def test_numerical_controls(edit):
    keys = [f"{i:03d}/alone/{k}" for i in job.RULE["native_clips"] for k in study.CACHED]
    keys += [f"{i:03d}/{kind}/{k}" for i in job.RULE["native_clips"]
             for kind in job.RULE["native_kinds"] for k in study.PLAYBACK]
    hashes = {k:"a"*64 for k in keys}
    paired = {k:dict(samples=8*cue.WIDTH,peak=0.,outside=0,cuda_sha256=h,native_sha256=h) for k,h in hashes.items()}
    assert job.summarize_native(paired,hashes)==dict(inputs=57,samples=70041600,peak=0.,outside=0)
    q = paired[keys[-1]]
    q.update(peak=.001,outside=2)
    assert job.summarize_native(paired,hashes)["outside"]==2
    if edit=="sha":q["cuda_sha256"]="b"*64
    if edit=="outside":q["outside"]=-1
    if edit=="samples":q["samples"]-=1
    if edit=="peak":q["peak"]=2.e-5
    if edit=="native":q["native_sha256"]="abc"
    if edit=="missing":del paired[keys[0]]
    if edit=="extra":paired["x"]=q
    with pytest.raises(ValueError):
        job.summarize_native(paired,hashes)


@pytest.mark.parametrize("key",["frames","mix_energy","target_energy","exact_residual","errors","source_sha256"])
def test_matched_original(key):
    q = measurement("natural")
    q["original_control_sha256"] = "a"*64
    old = deepcopy(q)
    old["source_sha256"] = dict(original="a"*64)
    job.checked_baseline(q,old)
    if key=="errors":old[key]["original"][0]+=1
    elif key=="source_sha256":old[key]["original"]="b"*64
    else:old[key]=None
    with pytest.raises(ArithmeticError):
        job.checked_baseline(q,old)


def test_rebuild_native_candidate_from_matched_inputs(monkeypatch):
    def analytic(wave):
        bass = .06 + wave + wave**3
        return np.stack((wave*.25,bass,wave*.125,wave-((wave*.25+bass)+wave*.125)))
    def render_many(waves):
        return [analytic(y) for y in waves]
    calls = []
    def worker(path,digest,wave):
        calls.append(job.native.digest(wave))
        return analytic(wave)
    monkeypatch.setattr(job,"native_render",worker)
    x = np.random.default_rng(71).normal(0.,.1,(2,cue.WIDTH)).astype(np.float32)
    back = cue.backgrounds(x,-x)
    alone = cue.render_set(back,render_many)
    views = {}
    for j,k in enumerate(job.RULE["native_kinds"]):
        wave = x*j
        trials,_ = cue.mixtures(wave,back)
        views[k] = (trials,{key:analytic(trials[key]) for key in study.PLAYBACK[:-1]})
        views[k][1]["half"] = cue.separate(wave,render_many)
    result = job.paired_native(None,None,back,alone,views)
    assert len(calls)==15 and len(result)==19
    assert all(v["peak"]==v["outside"]==0 and v["native_sha256"]==v["cuda_sha256"] for v in result.values())
    assert calls[:3]==[job.native.digest(back[key]) for key in study.CACHED]
