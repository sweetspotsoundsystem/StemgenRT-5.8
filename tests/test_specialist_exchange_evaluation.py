"""Score isolation, latency and positive and negative controls on generated data."""
from copy import deepcopy

import numpy as np
import pytest
import torch

from stemgenrt import specialist_exchange_evaluation as job, specialist_exchange_metrics as metrics
from stemgenrt import specialist_exchange as link, specialist_exchange_stream as stream
from stemgenrt.specialist import SpecialistSeparator
from stemgenrt.banded import BandSeparator


def example(view,db):
    targets = [1.]*4
    if "_" in view:
        named,mode = view.split("_")
        targets = [float((r==named)==(mode=="solo")) for r in metrics.ROLES]
    measurements = dict(mix=sum(targets),target=targets,error={
        k:[10.**(-v/10)]*4 for k,v in zip(metrics.METHODS,db,strict=True)})
    return {"first":deepcopy(measurements),"whole":measurements}


def groups(db=(0.,.1,.4,.25)):
    clip = {v:example(v,db) for v in metrics.VIEWS}
    result = {}
    for g,keys in metrics.STRATA.items():
        result[g] = []
        for k,n in zip(keys,metrics.COUNTS[g],strict=True):
            for i in range(n):
                result[g].append(dict(root=k,artist=f"{g}-{k}-{i}",cuts=[deepcopy(clip),deepcopy(clip)]))
    return result


@pytest.fixture
def short_bootstrap(monkeypatch):
    monkeypatch.setattr(metrics,"REPEATS",256)


@pytest.mark.parametrize("db,uses,prev",[
    ((0.,.1,.4,.25),True,True),((0.,.31,.34,.6),False,True),
    ((0.,.2,.18,.1),False,False),((0.,-.1,.35,-.4),True,False),((0.,0.,0.,0.),False,False)])
def test_joint_decision(short_bootstrap,db,uses,prev):
    out = metrics.report(groups(db))
    assert out["screen"] is uses and out["secondary"] is prev and not out["deployment_qualified"]
    for k,level in zip(link.ARMS,db[1:],strict=True):
        for group,row in out["scores"][k].items():
            assert row["eligible"]==metrics.N[group] and row["excluded"]==0
            for m,reference in zip(("release","local"),db[:2],strict=True):
                four = row["comparisons"][m]["four"]
                assert four["mean"]==pytest.approx(level-reference,abs=1.e-6)
                assert four["low"]==pytest.approx(four["high"])
                assert four["wins"]==metrics.N[group]*int(level>reference)


@pytest.mark.parametrize("view",metrics.VIEWS)
def test_regressions_are_visible(short_bootstrap,view):
    panel = groups()["commercial"]
    for artist in panel:
        for clip in artist["cuts"]:
            part = "first" if view in ("cold","jump","natural") else "whole"
            clip[view][part]["error"]["current"] = [2.]*4
    scores = metrics.group(panel,"commercial","current")
    failure = "cues" if part=="first" else "isolated_and_muted"
    assert not scores["passes"] and not scores["checks"][failure]
    assert scores["checks"]["gain"]


def test_noneligible_artists_and_strata(short_bootstrap):
    panel = groups()["studio"]
    for r in panel[:12]:
        for cut in r["cuts"]:
            for k in ("natural","cold","jump"):
                cut[k]["whole"]["target"][2] = 0.
    result = metrics.group(panel,"studio","current")
    assert (result["eligible"],result["excluded"])==(28,12)
    assert not result["checks"]["coverage"] and not result["passes"]


@pytest.mark.parametrize("what",("duplicate","missing","stratum","mismatch","negative","nan","solo","mute"))
def test_reject_misleading_scores(short_bootstrap,what):
    g = groups()
    rows = g["studio"]
    a = rows[0]["cuts"][0]
    if what=="duplicate":
        rows[1]["artist"] = rows[0]["artist"]
    if what=="missing":
        rows.pop()
    if what=="stratum":
        rows[1]["root"] = rows[-1]["root"]
    if what=="mismatch":
        a["cold"]["whole"]["mix"] += .1
    if what=="negative":
        a["natural"]["whole"]["error"]["current"][2] = -100.
    if what=="nan":
        a["cold"]["first"]["error"]["current"][2] = float("nan")
    if what=="solo":
        a["bass_solo"]["whole"]["target"][3] = 1.
    if what=="mute":
        a["other_absent"]["whole"]["target"][3] = .1
    with pytest.raises(ValueError):
        metrics.report(g)


def test_exact_bootstrap_against_direct_resampling():
    blocks = [np.arange(6.).reshape(3,2),np.arange(10.,30.).reshape(10,2)]
    stats = metrics.paired(blocks)
    generator = np.random.default_rng(metrics.SEED)
    samples = .5*sum(a[generator.integers(0,len(a),size=(20000,len(a)))].mean(1) for a in blocks)
    for j,s in enumerate(stats):
        assert s["mean"]==pytest.approx(.5*sum(a[:,j].mean() for a in blocks))
        assert [s["low"],s["high"]]==pytest.approx(np.percentile(samples[:,j],[2.5,97.5]))


def test_the_jump_changes_only_the_history():
    g = torch.Generator().manual_seed(4)
    def song():
        return {k:torch.randn((2,job.data.LENGTH),generator=g) for k in ("mixture",*metrics.ROLES)}
    a,b = song(),song()
    runs = list(job.clips(a,b))
    assert tuple(r[0] for r in runs)==metrics.VIEWS
    for i in (-2,-1):
        k,x,y,n = runs[i]
        assert torch.equal(x[...,n:],runs[0][1][...,job.data.WARM:])
        assert torch.equal(y[...,n:],runs[0][2][...,job.data.WARM:])
    assert torch.equal(runs[-1][1][0,:,:job.data.WARM],b["mixture"][:,:job.data.WARM])


def test_scoring_shares_the_correct_states():
    with torch.no_grad(),torch.random.fork_rng(devices=[]):
        torch.manual_seed(101)
        peers = {k:SpecialistSeparator(source=k) for k in ("drums","bass")}
        peers["vocals"] = BandSeparator()
        for m in peers.values():
            m.eval().requires_grad_(False)
        ads = {k:link.Exchange(k) for k in link.ARMS}
        for ad in ads.values():
            for m in ad.update:
                m.weight.normal_(std=.1)
        states = {k:stream.begin(peers,1,ads.get(k)) for k in metrics.METHODS}
        for n in (128,1024,512):
            x = torch.randn(1,2,n)
            y,t = job._step(peers,ads,x,states)
            job._audit_step(peers,ads,x,states,y,t)
            wrong = deepcopy(t)
            wrong["current"][8].add_(.01)
            with pytest.raises(ArithmeticError):
                job._audit_step(peers,ads,x,states,y,wrong)
            states = t


def test_energy_summary_preserves_channel_values():
    gen = torch.Generator().manual_seed(987)
    x = torch.randn((1,2,512),generator=gen)
    t = torch.randn((1,4,2,512),generator=gen)
    z = {key:torch.randn((1,4,2,512),generator=gen) for key in metrics.METHODS}
    def arr(v):
        return v.numpy().astype("d")[...,:127]
    result = job.energies(x,t,z,127)
    np.testing.assert_allclose(result["target"],np.square(arr(t)[0]).sum((1,2)))
    for k,y in z.items():
        np.testing.assert_allclose(result["error"][k],np.square(arr(y)[0]-arr(t)[0]).sum((1,2)))
