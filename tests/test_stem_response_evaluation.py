"""Check paired effects and the power target with analytic synthetic fixtures."""
import numpy as np
import pytest
import torch

from stemgenrt import stem_response_evaluation as score
from stemgenrt import stem_response_training as train


def case(view,ratio):
    target = [1.]*4
    for i,name in enumerate(score.metrics.ROLES):
        if view==name+"_solo":target=[float(j==i) for j in range(4)]
        if view==name+"_absent":target[i]=0.
    values = {k:[ratio if k=="response" else 1.]*4 for k in score.METHODS}
    info = dict(target=target,mix=3.,error=values)
    return dict(whole=info,conservation=0.)


def fixture(panel,ratio):
    def units(views):
        return [dict(root=root,cuts=[{v:case(v,ratio) for v in views} for _ in range(2)])
                for root in score.base.data.ROOTS[panel] for _ in range(4)]
    return units(score.SINGLE),units(score.base.data.masks.MODES)


@pytest.mark.parametrize("panel",score.base.data.PANELS)
@pytest.mark.parametrize("ratio",[.01,.012,.5,1.,1.05])
def test_identical_power_proportions_are_distinct_from_db_gates(panel,ratio):
    rows,pairs = fixture(panel,ratio)
    result = score.screen_card(panel,rows,pairs)
    gain = result["ordinary"]["response"]["start"]
    assert gain["mean"]==pytest.approx(-10*np.log10(ratio),abs=2.e-5)
    assert gain["n"]==8 and gain["wins"]==(8 if ratio<1. else 0)
    assert result["matched"]==(ratio<.95)
    assert result["hundredfold"]==(ratio<=.01)
    assert result["total"]["fraction"]["response"]==pytest.approx(ratio)


@pytest.mark.parametrize("fault",["controls","transitions","recurrent","stems","workers","matched"])
def test_one_bad_dimension_is_not_hidden_by_the_average(fault):
    rows,pairs = fixture("studio",.5)
    for row in pairs if fault=="transitions" else rows:
        for cut in row["cuts"]:
            def errors(view):
                return cut[view]["whole"]["error"]
            if fault=="controls":errors("drums_absent")["response"][0]=2.
            if fault=="transitions":errors("fade")["response"]=[1.1]*4
            if fault=="stems":errors("natural")["response"][2]=1.1
            if fault=="recurrent":errors("natural")["recurrent"]=[.4]*4
            if fault=="matched":errors("natural")["direct"]=[.5]*4
            if fault=="workers":errors("natural")["workers"]=[.4]*4
    result = score.screen_card("studio",rows,pairs)
    assert not result["matched"] and not result["gates"][fault]


def test_selection_is_determined_before_scoring():
    rows,_ = fixture("commercial",1.)
    assert score.controls(rows*2)==set(range(8))
    with pytest.raises(ValueError):score.controls(rows[:7])
    assert score.PROGRAM["measurements"]==1362
    assert score.PROGRAM["bootstrap"]==20000
    with pytest.raises(ValueError):score.outcomes({},{})


@pytest.mark.parametrize("operation",["fit","score","variants","batch"])
def test_cuda_guard_precedes_all_work(tmp_path,operation,monkeypatch):
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    p = dict(gpu_uuid="denied",stop_files=[])
    functions = dict(fit=train.fit,score=score.score,variants=score.variants,batch=score.score_batch)
    with pytest.raises(RuntimeError):functions[operation](p,"",tmp_path,{})
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("focus",score.train.task.SOURCES)
@pytest.mark.parametrize("spill",[0.,.1,.5,1.])
def test_known_removal_energy(focus,spill):
    keys = score.train.task.SOURCES
    t = torch.linspace(-1.,1.,4*2*128).view(4,2,128)
    dry = t.sum(0)
    full = {k:t.clone() for k in score.METHODS}
    edits = {}
    for j,role in enumerate(keys):
        ref = t.clone()
        ref[j].zero_()
        edits[role] = {k:ref.clone() for k in score.METHODS}
        bad = edits[role]["direct"]
        bad[j] += spill*t[j]
        bad[(j+1)%4] -= spill*t[j]
    doc = score.responses(full,edits,t,dry)
    rows = [dict(cuts=[dict(natural=dict(removals=doc))]*2)]*8
    stats = score.removal_summary(rows)
    assert stats[focus]["active"]==16 and stats[focus]["cuts"]==16
    test = stats[focus]["methods"]
    assert test["response"]==dict(response=1.,spill=0.,own=0.,combined=0.)
    assert test["direct"]["response"]==pytest.approx(1.-spill)
    assert test["direct"]["spill"]==pytest.approx(spill**2)
    assert test["direct"]["own"]==pytest.approx(spill**2)
    assert test["direct"]["combined"]==pytest.approx(2*spill**2)


def test_silent_source_has_no_ratio():
    t = torch.zeros(4,2,17)
    full = {k:t for k in score.METHODS}
    edits = dict.fromkeys(score.train.task.SOURCES,full)
    results = score.responses(full,edits,t,t[0])
    stats = score.removal_summary([dict(cuts=[dict(natural=dict(removals=results))])])
    assert all(obj==dict(active=0,cuts=1,methods={}) for obj in stats.values())
    with pytest.raises(ValueError):score.responses(full,{},t,t[0])


def test_collect_full_mute_diagnostics_from_existing_calls(monkeypatch):
    from stemgenrt.rhythm_measurements import intervention
    material = [{k:torch.full((2,128),float(i+1)) for i,k in enumerate(score.train.task.SOURCES)}
                for _ in range(2)]
    for a in material:a["mixture"]=sum(a.values())
    calls = []
    def fake(p,peers,nets,examples,audit=False,*,snapshots=None):
        calls.append((len(examples),audit))
        for x,t in examples:
            if snapshots is not None:
                snapshots.append((x,t,{k:t.clone() for k in score.METHODS}))
        return [dict() for _ in examples]
    monkeypatch.setattr(score,"score_batch",fake)
    items = [(i,k,intervention(m,k)) for i,m in enumerate(material) for k in score.SINGLE]
    rows = score.calculate({},None,None,items,True)
    assert calls==[(1,True)]+[(1,False)]*17
    for v in rows:assert set(v["natural"]["removals"])==set(score.train.task.SOURCES)
    ordinary = [v for v in items if v[1]=="natural"]
    assert score.calculate({},None,None,ordinary,False)==[{"natural":{}},{"natural":{}}]
    assert calls[-2:]==[(1,False)]*2


@pytest.mark.parametrize("engine",[score.base,score])
@pytest.mark.parametrize("size",[0,2,3,4])
def test_refuse_noncanonical_recording_batch(monkeypatch,engine,size):
    monkeypatch.setattr(engine.train,"require_cuda",lambda p:None)
    with pytest.raises(ValueError,match="one physical recording"):
        engine.score_batch({},None,None,[None]*size)


@pytest.mark.parametrize("engine",[score.base,score])
@pytest.mark.parametrize("names",[("natural",),tuple(score.base.data.masks.MODES)])
@pytest.mark.parametrize("audit",[True,False])
def test_score_one_stereo_stream_per_call(monkeypatch,engine,names,audit):
    calls = []
    def evaluate(p,peers,nets,examples,repeat=False,**kwargs):
        example, = examples
        calls.append((example,repeat))
        return [example]
    monkeypatch.setattr(engine,"score_batch",evaluate)
    items = [(j,k,(j,k)) for j in range(2) for k in names]
    actual = engine.calculate({},None,None,items,audit)
    assert calls==[(v,audit and i==0) for i,(_,_,v) in enumerate(items)]
    assert actual==[{k:(j,k) for k in names} for j in range(2)]


def test_original_block_schedule_and_label_independence(monkeypatch):
    from functools import partial
    from stemgenrt import worker_remix_data as cache
    c = score.core
    wave = torch.arange(2*(c.WARM+c.N),dtype=torch.float32).view(1,2,-1)
    target = wave[:,None].expand(-1,4,-1,-1)
    starts = []
    lengths = []
    def begin(peers,batch):
        assert batch==1
        starts.append(batch)
        return wave.new_zeros((1,2,c.H))
    def fake(peers,x,before):
        lengths.append(x.shape[-1])
        dry = torch.cat((before,x),-1)[...,:-c.H]
        return (x.new_zeros(1,1+x.shape[-1]//c.H,1),dry,
                dry[:,None].expand(-1,8,-1,-1),x[...,-c.H:])
    monkeypatch.setattr(cache.model.stream,"begin",begin)
    monkeypatch.setattr(c.data,"_cache",partial(cache._cache,summaries=fake))
    for labels in (target,-target):
        memory,bank,extended = score.base.playback_rows(None,wave,labels,lambda:None)
        assert torch.equal(bank[:,0],extended)
        assert torch.equal(extended,wave[...,c.WARM-c.PRE:])
        assert memory.shape[1]*c.H==c.N+c.PRE
    assert starts==[1,1]
    assert lengths==([32768]*4+[22656])*2
    with pytest.raises(ValueError,match="one physical recording"):
        score.base.playback_rows(None,wave.repeat(2,1,1),target,lambda:None)


@pytest.mark.parametrize("fault",["none","hash","energy","addresses"])
def test_reference_replay_requires_original_waveform(monkeypatch,tmp_path,fault):
    from copy import deepcopy
    import json
    base = score.base
    anchor = tmp_path/"original.json"
    key = "held.json.gz"
    path = tmp_path/key
    values = dict(mix=4.,target=[1.]*4,error=dict(release=[1.]*4))
    entry = dict(input="a"*64,aligned="b"*64,outputs=dict(release="c"*64),first=values,whole=values)
    prior = dict(root="test",panel="studio",index=0,artist="example",offsets=[0,128],
                 plan_sha256="p"*64,endpoints={},cuts=[dict(natural=entry),dict(natural=entry)])
    base.study.persist(path,prior)
    records = dict(files={key:base.sha(path)},endpoints={})
    anchor.write_text(json.dumps(records))
    p = dict(frozen_result=dict(path=str(anchor)),input_bindings={str(path):base.sha(path)},
             transfer_source=dict(sha256=prior["plan_sha256"]))
    current = deepcopy(prior)
    row = current["cuts"][0]["natural"]
    if fault=="none":
        base.compare_record(p,records,current,key)
        return
    if fault=="hash":row["outputs"]["release"]="d"*64
    if fault=="energy":row["first"]["error"]["release"][0]+=1.e-5
    if fault=="addresses":row["aligned"]="e"*64
    with pytest.raises(ArithmeticError):
        base.compare_record(p,records,current,key)
