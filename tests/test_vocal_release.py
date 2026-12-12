"""Causal release controls on synthetic audio. No fit or optimizer update."""
import copy

import pytest
import torch

from stemgenrt import vocal_release as release, vocal_release_evaluation as trial
from stemgenrt import pair_protection as guard


def fixture(n):
    g = torch.Generator().manual_seed(1166)
    x,f,y,a = torch.randn(4,2,2,n,generator=g)*.1
    y[...,128*15:] *= .09
    return x,f,y,a


def test_time_course_and_no_future_input():
    x = torch.ones(1,2,128*260)
    y = x*.65
    y[...,128*10:] = 0.
    weight,_ = release.detect(x,y)
    assert not weight[:,:10].count_nonzero()
    assert weight[0,17]==1. and weight[0,231]==1.
    assert weight[0,-1]==0.
    partial,state = release.detect(x[...,:128*41],y[...,:128*41])
    assert torch.equal(partial,weight[:,:41])
    other,_ = release.detect(x[...,128*41:],y[...,128*41:],state)
    assert torch.equal(other,weight[:,41:])
    with pytest.raises(ValueError):
        release.detect(x,y,(state[0],state[1][:,:-1]))


@pytest.mark.parametrize("mode",release.OPTIONS)
def test_aligned_stateful_calls_match_one_pass_and_tail(mode):
    x,f,v,c = fixture(38*128+8)
    candidate = None if mode=="half_drop" else c
    answer,_ = release.render(x,f,v,candidate,mode)
    assert torch.equal(answer[:,1],x-(f+answer[:,0]))
    steps = []
    state = None
    for i in range(0,x.size(-1),128):
        signals = [a[...,i:i+128] for a in (x,f,v,c)]
        dry,fixed,voice,second = signals
        pair,state = release.render(dry,fixed,voice,None if candidate is None else second,mode,state)
        steps.append(pair)
        old = torch.stack((voice,dry-(fixed+voice)),1)
        assert guard.inward(pair,old,dry[:,None]).all()
        assert torch.equal(pair[...,[0,-1]],old[...,[0,-1]])
    assert torch.equal(torch.cat(steps,-1),answer)
    reset,_ = release.render(x[...,:512],f[...,:512],v[...,:512],None if candidate is None else c[...,:512],mode)
    assert torch.equal(reset,answer[...,:512])


def test_scalar_control_uses_no_waveform_shape():
    x,f,v,c = fixture(17*128+3)
    weight = torch.ones(2,18)
    for factor in (-.25,1.5):
        wanted = v*min(1.,abs(factor))
        result = release.proposal(v,factor*v,weight,"level_drop")
        torch.testing.assert_close(result,wanted)
    assert torch.equal(release.proposal(v,None,weight,"half_drop"),.5*v)
    with pytest.raises(ValueError):
        release.render(x,f,v,None,"paired_drop")
    with pytest.raises(ValueError):
        release.render(x,f,v,c,"unknown")


@pytest.mark.parametrize("n",[1,32,128,301])
def test_silent_signals_are_fixed(n):
    z = torch.zeros(1,2,n)
    for mode in release.OPTIONS:
        pair,_ = release.render(z,z,z,torch.ones_like(z),mode)
        assert not pair.count_nonzero()
    with pytest.raises(ValueError):
        release.protect(z,z,z,z+float("nan"))


def test_independent_certificate_detects_rounded_tail_error():
    x,f,v,c = fixture(trial.corpus.END)
    original = torch.stack((v,x-(f+v)),1)
    answer,_ = release.render(x,f,v,c,"paired_drop")
    assert trial.certify(x,f,original,answer)==4*1427
    answer[...,0,0,-1] += 1.
    answer[:,1] = x-(f+answer[:,0])
    with pytest.raises(ArithmeticError):
        trial.certify(x,f,original,answer)


def test_earlier_replay_and_strict_physical_guard(monkeypatch, tmp_path):
    source = dict(entry=1,views={"test":dict(input_sha256="test",dry=[1.],truth=[1.],
                  errors={k:[2.] for k in trial.previous.BRANCHES})})
    recorded = copy.deepcopy(source)
    trial.replay(recorded,source)
    recorded["views"]["test"]["errors"]["paired"][0] += .001
    with pytest.raises(ArithmeticError):
        trial.replay(recorded,source)
    tab = {trial.previous.tag(*v):dict(n=40,mean=1.,lower=.1,worst=0.) for v in trial.previous.measures()}
    assert all(trial.decisions(tab,tab).values())
    tab["other_absent"]["worst"] = -.01
    assert not trial.decisions(tab,tab)["physical"]

    # Exercise report assembly with a real endpoint file. The earlier study
    # directory must survive iterating over every named comparison.
    earlier = tmp_path/"prior"
    earlier.mkdir()
    (earlier/"endpoint.json").write_text("{}")
    panels = {"studio":range(40),"commercial":range(64)}
    def roster(plan, digest, output):
        for panel,items in panels.items():
            for i in items:
                yield output/panel/f"{i:03}.json", {"panel":panel}

    fake = dict(entry={"item":{"root":"a"}},views={str(i):{} for i in range(7)})
    real_sha = trial.sha
    monkeypatch.setattr(trial,"prior_study",lambda plan:(None,None,earlier))
    monkeypatch.setattr(trial,"roster",roster)
    monkeypatch.setattr(trial,"read",lambda path:fake)
    monkeypatch.setattr(trial,"sha",lambda path:real_sha(path) if path.name=="endpoint.json" else "measured")
    monkeypatch.setattr(trial,"validate",lambda row,key,final:None)
    monkeypatch.setattr(trial,"replay",lambda left,right:None)
    monkeypatch.setattr(trial.previous,"effect",lambda *args:1.)
    monkeypatch.setattr(trial.metrics,"stats",lambda values,groups:dict(n=len(values),mean=1.,lower=.1,worst=0.))
    result = {}
    monkeypatch.setattr(trial,"save",lambda path,data:result.update(data))
    trial.report({"held":panels},"plan",tmp_path)
    assert result["endpoint_sha256"]==real_sha(earlier/"endpoint.json")
    assert result["reproduced"]==728 and len(result["files"])==104
    assert all(set(t)=={a+"_vs_"+b for a,b in trial.PAIRS} for t in result["panels"].values())
