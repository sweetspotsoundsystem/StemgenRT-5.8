"""Check history scores, level controls and matched evidence."""
from copy import deepcopy
import math
import pytest

from stemgenrt import estimated_bass_history as signal
from stemgenrt import estimated_history_evaluation as job
from stemgenrt import estimated_history_metrics as scores


def row(kind):
    event = dict(before=1.,after=.01,gate=.5,scale=.92)
    if kind=="natural":
        event = dict(before=1.,after=1.,gate=0.,scale=.99)
    err = {}
    for k in signal.NAMES:
        power = .8 if k=="estimated" and kind!="natural" else 1.
        if k=="level" and kind=="stop":power = .8
        err[k] = dict(bass=[power]*3,other=[.5]*3)
    source = [0.]*3 if kind=="stop" else [.25]*3
    return dict(energy=[2.]*3,source_energy=source,errors=err,event=event,unmatched=0,
                same_continuation=True,unchanged_drums_vocals=True,exact_residual=True)


def group():
    return {k:row(k) for k in signal.CONDITIONS}


def test_complete_artist_score():
    panels = {"studio":[group() for _ in range(37)],"commercial":[group() for _ in range(32)]}
    outcome = scores.summarize(panels)
    for key,n in (("studio",37),("commercial",32)):
        info = outcome[key]
        assert len(info["measures"])==144 and info["passed"] and not info["unmatched"]
        assert info["active"]==dict(stop=n,quiet=n,natural=0)
        for name,s in info["measures"].items():
            a,b,kind,source,time = name.split("/")
            assert s["n"]==n and (s["ci95"] is not None)==(a=="estimated")
            better = (source=="bass" and kind!="natural"
                      and (a=="estimated" and (b!="level" or kind=="quiet") or a=="level" and kind=="stop"))
            assert s["wins"]==(n if better else 0)
            expected = 10.*math.log10((1.+2.e-8)/(.8+2.e-8)) if better else 0.
            assert math.isclose(s["mean"],expected,abs_tol=1.e-9)


@pytest.mark.parametrize("kind",signal.CONDITIONS)
@pytest.mark.parametrize("edit",["unmatched","control","missing","target","negative","inf","gate","scale",
                                 "continuation","drums","residual","duration"])
def test_invalid_measurement(kind,edit):
    data = row(kind)
    scores.check(kind,data)
    if edit=="unmatched":data["unmatched"]=-1
    if edit=="control":del data["errors"]["level"]["bass"]
    if edit=="missing":del data["errors"]["unblended"]
    if edit=="target":data["source_energy"]=[0. if kind!="stop" else 1.]*3
    if edit=="negative":data["errors"]["ordinary"]["bass"][0]=-1.
    if edit=="inf":data["energy"][0]=math.inf
    if edit=="gate":data["event"]["gate"]=.13
    if edit=="scale":data["event"]["scale"]=2.
    if edit=="continuation":data["same_continuation"]=False
    if edit=="drums":data["unchanged_drums_vocals"]=False
    if edit=="residual":data["exact_residual"]=False
    if edit=="duration":data["energy"].append(1.)
    with pytest.raises(ValueError):
        scores.check(kind,data)


def test_only_equal_level_stop_compares():
    q = row("stop")
    q["errors"]["level"]["bass"][2] += .0001
    with pytest.raises(ValueError):
        scores.check("stop",q)
    q["unmatched"] = 1
    scores.check("stop",q)


def test_no_change_when_untriggered():
    q = row("natural")
    q["errors"]["estimated"]["other"][-1] += 1.e-9
    with pytest.raises(ValueError):
        scores.check("natural",q)


@pytest.mark.parametrize("k",["energy","source_energy","future_sha256","absent_sha256","present_sha256",
                              "ordinary","oracle","exact_replay","exact_transplant","same_audio_history","delta"])
def test_previous_control_is_mandatory(k):
    current = row("quiet")
    current.update(future_sha256="a"*64,absent_sha256="b"*64,present_sha256="c"*64,oracle_difference=[1.,2.,3.])
    previous = deepcopy(current)
    previous.update(errors={"00":current["errors"]["oracle"],"11":current["errors"]["ordinary"]},
                    change_from_absent={"11":current["oracle_difference"]},same_audio_history=True,
                    exact_replay=True,exact_transplant=True)
    job.match(current,previous)
    if k in ("ordinary","oracle"):current["errors"][k]=None
    elif k=="delta":current["oracle_difference"]=[1.,2.,4.]
    else:previous[k]=None
    with pytest.raises(ArithmeticError):
        job.match(current,previous)


@pytest.mark.parametrize("edit",["stop","quiet","shape","scaled","silent","late","late_other","other",
                                 "natural","worst","interval","artists","missing_hop"])
def test_each_decision_can_fail(edit):
    book = {scores.label(a,b,k,s,t):dict(n=32,wins=28,mean=.7,worst=0.,ci95=[.5,.9])
            for a,b in scores.PAIRS for k in signal.CONDITIONS for s in scores.STEMS for t in scores.TIMES}
    def find(k,s="bass",t="early",b="ordinary"):
        return book["estimated/"+b+"/"+k+"/"+s+"/"+t]
    assert all(scores.decision(book,0).values())
    if edit=="stop":find("stop")["mean"]=.499
    if edit=="quiet":find("quiet")["mean"]=.099
    if edit=="shape":find("quiet",b="level")["mean"]=.029
    if edit=="scaled":find("stop",b="scaled_history")["mean"]=.099
    if edit=="silent":find("stop",b="silent_history")["ci95"]=[0.,.1]
    if edit=="late":find("quiet",t="late")["mean"]=-.051
    if edit=="late_other":find("stop","other","late")["mean"]=-.051
    if edit=="other":find("quiet","other")["mean"]=-.031
    if edit=="natural":find("natural")["mean"]=-.021
    if edit=="worst":find("natural","other","late")["worst"]=-.51
    if edit=="interval":find("quiet")["ci95"]=[-.01,.9]
    if edit=="artists":find("stop")["n"]=24
    assert not all(scores.decision(book,int(edit=="missing_hop")).values())


@pytest.mark.parametrize("period",scores.TIMES)
def test_exclude_inactive_dry(period):
    q = row("stop")
    q["energy"] = [0.,0.,0.]
    assert scores.change(q,"estimated","ordinary","bass",period) is None
    assert scores.stats([None,None],True)["n"]==0
