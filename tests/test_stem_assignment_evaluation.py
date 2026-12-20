"""Check paired effects and the power target with analytic synthetic fixtures."""
import numpy as np
import pytest
import torch

from stemgenrt import stem_assignment_evaluation as score
from stemgenrt import stem_assignment_training as train


def case(view,ratio):
    target = [1.]*4
    for i,name in enumerate(score.metrics.ROLES):
        if view==name+"_solo":target=[float(j==i) for j in range(4)]
        if view==name+"_absent":target[i]=0.
    values = {k:[ratio if k=="assignment" else 1.]*4 for k in score.METHODS}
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
    gain = result["ordinary"]["assignment"]["start"]
    assert gain["mean"]==pytest.approx(-10*np.log10(ratio),abs=2.e-5)
    assert gain["n"]==8 and gain["wins"]==(8 if ratio<1. else 0)
    assert result["matched"]==(ratio<.95)
    assert result["hundredfold"]==(ratio<=.01)
    assert result["total"]["fraction"]["assignment"]==pytest.approx(ratio)


@pytest.mark.parametrize("fault",["controls","transitions","response","stems","workers","matched","exchange"])
def test_one_bad_dimension_is_not_hidden_by_the_average(fault):
    rows,pairs = fixture("studio",.5)
    for row in pairs if fault=="transitions" else rows:
        for cut in row["cuts"]:
            def errors(view):
                return cut[view]["whole"]["error"]
            if fault=="controls":errors("drums_absent")["assignment"][0]=2.
            if fault=="transitions":errors("fade")["assignment"]=[1.1]*4
            if fault=="stems":errors("natural")["assignment"][2]=1.1
            if fault=="response":errors("natural")["response"]=[.4]*4
            if fault=="exchange":errors("natural")["exchange"]=[.3]*4
            if fault=="matched":errors("natural")["separate"]=[.5]*4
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


def test_collect_full_mute_diagnostics_from_existing_calls(monkeypatch):
    from stemgenrt.rhythm_measurements import intervention
    material = [{k:torch.full((2,128),float(i+1)) for i,k in enumerate(score.task.paired.SOURCES)}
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
    for v in rows:assert set(v["natural"]["removals"])==set(score.task.paired.SOURCES)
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


def test_slots_independent_of_predictions():
    held={s:[dict(root=str(i//6),artist=f"{s}_{i}") for i in range(12)]
          for s in score.base.data.PANELS}
    expected=[(s,i) for s in held for i in [0,1,2,3,6,7,8,9]]
    assert train.monitor.slots(dict(held=held))==expected
    a,b=held["studio"][:2]
    a["artist"]=b["artist"]
    with pytest.raises(ValueError):train.monitor.slots(dict(held=held))


@pytest.mark.parametrize("fault",["audio","aligned","first","whole","release","assignment","bound","none"])
def test_match_trajectory_to_endpoint(tmp_path,monkeypatch,fault):
    import copy
    keys=train.PREVIEW
    a=dict(input="x",aligned="t",outputs=dict.fromkeys(keys,"y"),conservation=0.,
           first=dict(error={k:[1.]*4 for k in keys}),whole=dict(error={k:[2.]*4 for k in keys}))
    z=copy.deepcopy(a)
    monkeypatch.setattr(train.monitor,"slots",lambda p:[("test",0)])
    monkeypatch.setattr(score,"read",lambda p:dict(records=[a]))
    monkeypatch.setattr(score.base.study,"compressed",lambda p:dict(cuts=[dict(natural=z)]))
    if fault=="audio":z["input"]="w"
    if fault=="aligned":z["aligned"]="o"
    if fault=="bound":z["conservation"]=1.
    if fault in ("first","whole"):z[fault]["error"]["assignment"][0]=.5
    if fault in ("release","assignment"):z["outputs"][fault]="wrong"
    if fault=="none":
        score.compare_final({},tmp_path)
    else:
        with pytest.raises(ArithmeticError):
            score.compare_final({},tmp_path)


@pytest.mark.parametrize("active", [1., .01, .009999, 0.])
def test_four_source_share_has_an_inclusive_boundary(active):
    rows,_ = fixture("studio",.5)
    expected = active >= .01
    for row in rows:
        for cut in row["cuts"]:
            cut["natural"]["whole"]["target"] = ([.01,.01,.97,.01] if active == .01
                else [1.,1.,1.,1.] if active == 1. else [1./3.,1./3.,1./3.,active])
    result = score.dense_music(rows)
    assert result["passes"] == expected
    assert result["passages"] == (16 if expected else 0)


def test_one_large_success_cannot_pass_the_dense_subset():
    rows,_ = fixture("studio",1.)
    one = rows[0]["cuts"][0]["natural"]["whole"]
    one["error"]["start"] = [1000.]*4
    one["error"]["separate"] = [1000.]*4
    result = score.dense_music(rows)
    assert not result["passes"] and result["passages"] == 16
    assert all(v["wins"] == 1 and v["db"] > 10. for v in result["effects"].values())


@pytest.mark.parametrize("fault", ["zero","nan","negative","source_count","power","short"])
def test_degenerate_dense_panel(fault):
    rows,_ = fixture("studio",.1)
    x = rows[0]["cuts"][0]["natural"]["whole"]
    if fault == "zero":
        x["target"] = [0.]*4
        assert score.dense_music(rows)["passages"] == 15
        return
    if fault == "nan":x["target"][3] = float("nan")
    if fault == "negative":x["target"][0] = -1.
    if fault == "source_count":x["target"].pop()
    if fault == "power":x["error"]["assignment"][0] = -1.
    if fault == "short":x["error"]["start"].pop()
    with pytest.raises(ValueError):
        score.dense_music(rows)


@pytest.mark.parametrize("name", score.METHODS[:-1])
@pytest.mark.parametrize("field", ["input","aligned","conservation","hash","first","whole","power","mix","mute","physical"])
def test_every_reference_must_replay(name, field):
    from copy import deepcopy
    methods = score.METHODS
    facts = dict(target=[3.]*4,mix=12.,error={k:[1.]*4 for k in methods})
    old = dict(input="signal",aligned="labels",conservation=0.,
        outputs={k:"ok"for k in methods},first=deepcopy(facts),whole=deepcopy(facts),
        removals={stem:dict(energy=1.,mix=2.,methods={k:[.1,.4] for k in methods})
                  for stem in train.control.earlier.SOURCES})
    new = deepcopy(old)
    new["outputs"]["assignment"] = "different"
    score.matched_record(new,old)
    if field in ("input","aligned","conservation"):new[field] = "changed"
    if field == "hash":new["outputs"][name] = "changed"
    if field in ("first","whole"):new[field]["error"][name][1] = 2.
    if field == "power":new["whole"]["target"][0] = 0.
    if field == "mix":new["first"]["mix"] = 0.
    if field == "mute":new["removals"]["bass"]["methods"][name][0] = 1.
    if field == "physical":new["removals"]["other"]["energy"] = 2.
    with pytest.raises(ArithmeticError):
        score.matched_record(new,old)
