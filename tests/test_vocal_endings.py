"""Synthetic references and statistics for the frozen Vocal control. No fitted models."""
from copy import deepcopy
import math

import pytest
import torch

from stemgenrt import vocal_endings_data as data, vocal_endings_evaluation as study
from stemgenrt import vocal_gate_data as corpus, vocal_gate_evaluation as previous


def audio(future):
    y = torch.full((2,corpus.LENGTH),.25)
    y[...,corpus.history.CUT:] *= future
    return {"vocals":y,"mixture":y+.125}


@pytest.mark.parametrize(("ratio","kind"),[(0.,"ending"),(.04,"ending"),(.125,None),
                                              (.25,"fade"),(.375,"fade"),(.5,"fade"),(.75,None)])
def test_real_endings_require_audible_lead_and_tail_context(ratio,kind):
    cut = audio(ratio)
    assert data.category(data.levels(cut))==kind
    cut["mixture"] = cut["vocals"]
    assert data.category(data.levels(cut)) is None
    cut["vocals"].zero_()
    assert data.category(data.levels(cut)) is None


def test_reference_assignment_never_inspects_a_prediction(monkeypatch):
    starts = [i*196608 for i in range(4)]
    songs = [audio(ratio) for ratio in (1.,.375,.04,0.)]
    n = starts[-1]+corpus.LENGTH
    full = {k:torch.zeros(2,n) for k in songs[0]}
    for at,clip in zip(starts,songs,strict=True):
        for key,v in clip.items():
            full[key][:,at:at+corpus.LENGTH] = v
    def load(plan,tracks,item,length):
        assert item["offsets"]==[0] and length==n
        return [full]
    monkeypatch.setattr(data.rhythm_frozen,"read_song",load)
    row = data.select(None,None,dict(offsets=starts,frames=n))
    assert row["ordinary"]==row["event"]["offset"]==0 and row["searched"]==3
    assert row["ending"]["offset"]==starts[2] and row["fade"]["offset"]==starts[1]
    assert data.jobs(row)[-2:]==[("ending",starts[2],"natural"),("fade",starts[1],"natural")]
    assert len(data.jobs(row))==9
    clips = dict(zip(starts,songs,strict=True))
    study.check_audio(row,clips)
    clips[starts[2]] = audio(.3)
    with pytest.raises(ArithmeticError):
        study.check_audio(row,clips)


@pytest.mark.parametrize("positions",[[],[-4096],[0,0],[3],[True],[4096]])
def test_incomplete_addresses(positions):
    with pytest.raises(ValueError):
        data.select(None,None,dict(offsets=positions,frames=corpus.LENGTH))


def test_silence_is_eligible_on_endings_only():
    record = dict(dry=[1.,1.,1.],truth={"vocals":[0.,0.,0.]},
                  errors={"level_drop":{"vocals":[.25,.25,2.]},"base":{"vocals":[1.,1.,1.]}})
    row = {"views":{"ending":record,"fade":record}}
    def metric(kind):
        return study.effect(row,kind,"vocals","primary","level_drop","base")
    assert metric("ending")==pytest.approx(10*math.log10((2.+2.e-8)/(.5+2.e-8)))
    assert metric("fade") is None
    record["dry"] = [0.,0.,1.]
    assert metric("ending") is None
    del row["views"]["ending"]
    assert metric("ending") is None


def design():
    size = 3*196608
    desc = dict(id="a",frames=size,artist="test")
    prior = dict(item=desc,ordinary=0,event=None)
    current = prior | dict(ordinary=196608,ending=None,fade=None)
    other = dict(manifest={"digest":"unchanged"},models={"foo":"frozen"})
    old = dict(schedule=[dict(artist="fit")],held={"studio":[prior]},**other)
    spec = dict(panels=dict(studio=1),coverage=dict(studio=dict(event=0,ending=0,fade=0,inputs=5)))
    return dict(held={"studio":[current]},objective=spec,**other),old


@pytest.mark.parametrize("change",["source","fit","same","near","frames","count","mislabel"])
def test_reuse_or_bad_coverage_rejected(change):
    plan,old = design()
    study.validate_addresses(plan,old)
    row = plan["held"]["studio"][0]
    if change=="source":
        plan["models"] = {}
    if change=="fit":
        old["schedule"][0]["artist"] = "test"
    if change=="same":
        row["ordinary"] = 0
    if change=="near":
        row["ordinary"] = 4096
    if change=="frames":
        row["ordinary"] = row["item"]["frames"]
    if change=="count":
        plan["objective"]["coverage"]["studio"]["inputs"] = 2
    if change=="mislabel":
        row["ending"] = dict(offset=196608,levels=data.levels(audio(1.)))
    with pytest.raises(ValueError):
        study.validate_addresses(plan,old)


def test_report_uses_previous_endpoint_and_observed_view_count(tmp_path,monkeypatch):
    plan,_ = design()
    plan["prior_plan"] = str(tmp_path/"experiment-plan.json")
    saved = tmp_path/"records"
    saved.mkdir()
    endpoint = saved/"endpoint.json"
    endpoint.write_text("{}")
    path = tmp_path/"studio/000.json"
    path.parent.mkdir()
    path.write_text("{}")
    row = {"entry":plan["held"]["studio"][0] | dict(item={"root":"one"}),"views":dict.fromkeys(corpus.TESTS)}
    monkeypatch.setattr(study,"load_parent",lambda p:(None,None,saved))
    monkeypatch.setattr(study,"read",lambda f:row)
    monkeypatch.setattr(study,"validate",lambda r,k,final:None)
    monkeypatch.setattr(study,"effect",lambda *args:None)
    result = {}
    monkeypatch.setattr(study,"save",lambda p,value:result.update(value))
    study.report(plan,"digest",tmp_path)
    assert result["inputs"]==5 and result["certificates"]==5*6*study.replay.COUNT
    assert result["endpoint_sha256"]==study.sha(endpoint)
    assert len(result["panels"]["studio"])==16
    assert all(len(tab)==38 for tab in result["panels"]["studio"].values())
    assert result["leads"]=={"level_drop":False}


@pytest.mark.parametrize("key",["ending_vocals_primary","ending_other_primary","fade_other_primary",
                                "fade_vocals_primary","stop_vocals_primary","vocals_solo"])
def test_only_fixed_primary_can_pass(key):
    assert len(list(study.measures()))==38
    table = {previous.tag(*ids):dict(n=24,mean=1.,lower=.25,worst=0.) for ids in study.measures()}
    compare = {"level_drop_vs_base":table,"level_drop_vs_ordinary_drop":deepcopy(table)}
    assert all(study.decision(compare).values())
    table[key]["n"] = 15
    assert not all(study.decision(compare).values())
    table[key].update(n=20,mean=-.01,lower=-.05,worst=-.1)
    assert not all(study.decision(compare).values())
