"""Score isolation, latency and positive and negative controls on generated data."""
from copy import deepcopy

import numpy as np
import pytest
import torch

from stemgenrt import mask_competition_evaluation as job, mask_competition_metrics as metrics
from stemgenrt import mask_competition as link, specialist_exchange_stream as stream
from stemgenrt.specialist import SpecialistSeparator
from stemgenrt.banded import BandSeparator


def example(view,db):
    targets = [1.]*4
    if "_" in view:
        named,mode = view.split("_")
        targets = [float((r==named)==(mode=="solo")) for r in metrics.base.ROLES]
    measurements = dict(mix=sum(targets),target=targets,error={
        k:[10.**(-v/10)]*4 for k,v in zip(metrics.METHODS,db,strict=True)})
    return {"first":deepcopy(measurements),"whole":measurements}


def groups(db=(0.,.1,.4,.25)):
    clip = {v:example(v,db) for v in metrics.base.VIEWS}
    result = {}
    for g,keys in metrics.base.STRATA.items():
        result[g] = []
        for k,n in zip(keys,metrics.base.COUNTS[g],strict=True):
            for i in range(n):
                result[g].append(dict(root=k,artist=f"{g}-{k}-{i}",cuts=[deepcopy(clip),deepcopy(clip)]))
    return result


@pytest.fixture
def short_bootstrap(monkeypatch):
    monkeypatch.setattr(metrics.base,"REPEATS",256)


def decks(subjects,db=(0.,.1,.4,.25)):
    pairs = job.data.pairs(subjects)
    clip = {mode:example(mode,db) for mode in job.data.MODES}
    return {panel:[pair|dict(cuts=[deepcopy(clip),deepcopy(clip)]) for pair in rows]
            for panel,rows in pairs.items()}


@pytest.mark.parametrize("db,main,open_",[
    ((0.,.1,.4,.25),True,True),((0.,.31,.34,.6),False,True),
    ((0.,.2,.18,.1),False,False),((0.,-.1,.35,-.4),True,False),((0.,0.,0.,0.),False,False)])
def test_all_thresholds(short_bootstrap,db,main,open_):
    artists = groups(db)
    pair = decks(artists,db)
    result = metrics.report(artists,pair)
    assert result["screen"] is main and result["secondary"] is open_
    assert not result["deployment_qualified"]
    for arm,level in zip(link.ARMS,db[1:],strict=True):
        for panel,c in result["scores"][arm].items():
            assert c["eligible"]==metrics.base.N[panel]
            assert c["comparisons"]["local"]["four"]["mean"]==pytest.approx(level-db[1],abs=1.e-6)
            for z in c["transitions"].values():
                assert z["n"]==metrics.base.N[panel]//2
                assert z["mean"]==pytest.approx(level,abs=1.e-6)
                assert z["low"]==pytest.approx(z["high"],abs=1.e-9)


@pytest.mark.parametrize("mode,part,level,check",[
    ("fade","whole",.05,"fade"),("cut","whole",-.001,"cut"),
    ("fade","first",-.025,"transition_starts"),("cut","first",-.035,"transition_starts")])
@pytest.mark.parametrize("panel",["studio","commercial"])
def test_separate_transition_regressions(short_bootstrap,mode,part,level,check,panel):
    g = groups()
    p = decks(g)
    for pair in p[panel]:
        for cut in pair["cuts"]:
            cut[mode][part]["error"]["joint"] = [10.**(-level/10)]*4
    result = metrics.report(g,p)
    assert not result["screen"] and result["secondary"]
    assert not result["scores"]["joint"][panel]["checks"][check]


@pytest.mark.parametrize("bad",["target","loss","group","pair","coverage","duplicate","missing"])
def test_incomplete_or_corrupt_measurements(short_bootstrap,bad):
    g = groups()
    p = decks(g)
    first = p["studio"][0]
    z = first["cuts"][0]["fade"]["whole"]
    if bad=="target":
        z["target"][1] = float("nan")
    elif bad=="loss":
        z["error"]["open"][3] = -.01
    elif bad=="group":
        first["root"] = "commercial"
    elif bad=="pair":
        first["artists"][0] = first["artists"][1]
    elif bad=="duplicate":
        g["commercial"][0]["artist"] = g["studio"][0]["artist"]
    elif bad=="coverage":
        for pair in p["studio"]:
            for cut in pair["cuts"]:
                cut["fade"]["whole"]["target"][0] = 0.
    else:
        first["cuts"].pop()
    with pytest.raises(ValueError):
        metrics.report(g,p)


@pytest.mark.parametrize("panel",["studio","commercial"])
def test_eligibility_masks_partners_as_a_unit(short_bootstrap,panel):
    g = groups()
    p = decks(g)
    for x in p[panel][1]["cuts"]:
        x["fade"]["whole"]["target"][0] = 0.
    rows = metrics.deck_panel(p[panel],panel)["joint"]
    assert rows["fade_whole"]["n"]==rows["fade_first"]["n"]==len(p[panel])-1
    assert rows["cut_whole"]["n"]==rows["cut_first"]["n"]==len(p[panel])


def test_partners_are_disjoint_and_deterministic():
    g = groups()
    result = job.data.pairs(g)
    assert job.data.pairs(g)==result
    for k,v in result.items():
        assert sorted(i for pair in v for i in pair["artists"])==list(range(metrics.base.N[k]))
        assert all(g[k][i]["root"]==pair["root"] for pair in v for i in pair["artists"])
    g["commercial"].pop()
    with pytest.raises(ValueError):
        job.data.pairs(g)


def test_scoring_shares_the_correct_states():
    with torch.no_grad(),torch.random.fork_rng(devices=[]):
        torch.manual_seed(101)
        peers = {k:SpecialistSeparator(source=k) for k in ("drums","bass")}
        peers["vocals"] = BandSeparator()
        for m in peers.values():
            m.eval().requires_grad_(False)
        ads = {k:link.Competition(k) for k in link.ARMS}
        for ad in ads.values():
            for m in ad.update:
                m.weight.normal_(std=.1)
        states = {k:stream.begin(peers,1,ads.get(k)) for k in metrics.METHODS}
        for n in (128,1024,512):
            x = torch.randn(1,2,n)
            y,t = job._step(peers,ads,x,states)
            job.base._audit_step(peers,ads,x,states,y,t,playback=link.render)
            wrong = deepcopy(t)
            wrong["joint"][8].add_(.01)
            with pytest.raises(ArithmeticError):
                job.base._audit_step(peers,ads,x,states,y,wrong,playback=link.render)
            states = t
