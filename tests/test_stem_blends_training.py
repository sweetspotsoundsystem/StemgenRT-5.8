"""No optimizer is allowed to initialize on CPU, even for a single update."""
import copy
import json

import pytest
import torch

from stemgenrt import stem_blends_training as train
from stemgenrt import stem_blends_export as export
from stemgenrt import recurrent_screen as core, stem_blends as task
from stemgenrt.specialist import SpecialistSeparator
from stemgenrt.banded import BandSeparator


def plan():
    return json.loads(json.dumps(train.CONFIG|dict(training=train.TRAINING,objective=train.RULE,
          live_contract=train.LIVE,stop_files=["STOP"],source_bindings={"test":1},
          input_bindings={"seed":1},seeds={"workers":{},"start":{}})))


def test_reconstruction_of_exact_recipe():
    p = plan()
    train.settings(p)
    assert train.TOTAL==2240 and train.REPLAYS==(2,141,1121,2101) and train.INTERVAL==20
    assert train.CONFIG["optimizer_updates"]==4480 and train.CONFIG["repeated_updates"]==8
    assert train.CONFIG["fit_device"]==train.CONFIG["score_device"]=="cuda"
    assert train.TRAINING["gradient_hops"]==520 and train.TRAINING["artists"]==70
    assert train.TRAINING["loss_settings"]["natural_weight"]==.8


@pytest.mark.parametrize("k",sorted(train.CONFIG))
def test_reject_config_changes(k):
    p = plan()
    p[k]=None
    with pytest.raises(ValueError):train.settings(p)


@pytest.mark.parametrize("k",sorted(train.TRAINING))
def test_reject_changed_schedule_and_recipe(k):
    p = plan()
    p["training"][k]=None
    with pytest.raises(ValueError):train.settings(p)


@pytest.mark.parametrize("k",sorted(train.RULE))
def test_gate_is_fixed_before_scoring(k):
    p = plan()
    p["objective"][k]=None
    with pytest.raises(ValueError):train.settings(p)


@pytest.mark.parametrize("k",sorted(train.LIVE))
def test_no_silent_type_coercion_or_extra_latency(k):
    p = plan()
    v = p["live_contract"][k]
    p["live_contract"][k] = int(v) if type(v) is bool else float(v) if type(v) is int else None
    with pytest.raises(ValueError):train.settings(p)


@pytest.mark.parametrize("key",["new","prepare","fit","update","restore","save","capture","score"])
def test_cpu_never_initializes_optimizer_or_training_state(key,tmp_path,monkeypatch):
    p = plan()|dict(gpu_uuid="invalid",stop_files=[])
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES","")
    def forbidden(*args,**kwargs):pytest.fail("Optimizer reached on CPU")
    monkeypatch.setattr(torch.optim,"AdamW",forbidden)
    def score():
        from stemgenrt import stem_blends_evaluation as ev
        ev.score(p,"-",tmp_path,{})
    calls = dict(new=lambda:train.trial.new(p,{}),prepare=lambda:train.data.prepare(p,"-",tmp_path,{},0),
            fit=lambda:train.fit(p,"-",tmp_path,{}),update=lambda:train.trial.update(p,{},{},{},1),
            restore=lambda:train.restore(p,{},tmp_path,"-","-","-"),
            save=lambda:train.trial.bundle(p,"-","-",{},[],[]),
            capture=lambda:train.prior.raw_pair(p,{},None,None),score=score)
    with pytest.raises(RuntimeError):calls[key]()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("key",["head","workers"])
def test_rate(key):
    y = [train.rate(j,key) for j in range(1,2241)]
    peak = train.prior.HEAD_RATE if key=="head" else train.prior.CORE_RATE
    assert y[79]==pytest.approx(peak) and y[-1]==pytest.approx(.1*peak)
    assert all(v>u for u,v in zip(y[:79],y[1:80]))
    assert all(v<u for u,v in zip(y[79:],y[80:]))
    for i in (True,0,2241,2.):
        with pytest.raises(ValueError):train.rate(i,key)


def peers():
    result = {k:SpecialistSeparator(source=k) for k in ("drums","bass")}
    result["vocals"] = BandSeparator()
    return {k:v.requires_grad_(False).eval() for k,v in result.items()}


@pytest.mark.parametrize("arm",task.ARMS)
@torch.no_grad()
def test_full_checkpoint_round_trip(arm):
    source = peers()
    seed = core.model.base.StemAttentionRemix("joint").eval().requires_grad_(False)
    before = train.seal(torch.nn.ModuleDict(source).state_dict())
    net = train.earlier.private(source,seed).eval().requires_grad_(False)
    for v in net.parameters():v.add_(.0001)
    expected = net.state_dict()
    old = train.earlier.private(source,seed).state_dict()
    weights = {k:(expected if k==arm else old) for k in train.ARMS}
    result = export.build(source,seed,weights,arm)
    assert train.seal(torch.nn.ModuleDict(source).state_dict())==before
    assert not result.training and not any(v.requires_grad for v in result.parameters())
    for k in source:
        assert result.peers[k] is not source[k]
        assert train.seal(result.peers[k].state_dict())==train.seal(net["workers"][k].state_dict())
    assert train.seal(result.adapter.state_dict())==train.seal(net["head"].state_dict())
    assert result.adapter.arm=="joint"
    assert result.algorithmic_latency_samples==255
    with pytest.raises(ValueError):export.build(source,seed,weights,"joint")
    incomplete = copy.copy(weights[arm])
    del incomplete[next(k for k in incomplete if "workers." in k)]
    with pytest.raises(RuntimeError):export.build(source,seed,weights|{arm:incomplete},arm)



def test_save_before_and_after_every_independent_replay():
    for step in (*train.REPLAYS,*train.monitor.MARKS):
        assert train.should_save(step)
    assert all(train.should_save(step-1) for step in train.REPLAYS)
    assert all(train.should_save(step) for step in range(140,2241,140))
    assert all(train.should_save(step) for step in range(20,2241,20))
    assert train.monitor.MARKS[-1]==train.TOTAL
    assert not train.TRAINING["select_on_preview"]
    assert train.trial.total==train.TOTAL and train.trial.replays==train.REPLAYS
    assert train.TRAINING["input_examples"]==7*train.TOTAL


def schedule():
    visits=train.data.visits
    rows=[]
    for i in range(1120):
        rows.append(dict(offset=65536+i*4096,artist=str(i%70),id=str(i),donor=(i-1 if i%2 else None)))
    order=[]
    for page in range(16):
        start=280*(page//4)
        order.extend([[i,i+1] for i in range(start,start+280,2)])
    offsets=[[u["offset"]+4096*j for u in rows]for j in range(visits.VISITS)]
    return dict(schedule=rows,order=order,visits=dict(offsets=offsets))


def test_checkpoint_pins_only_consumed_pages(tmp_path):
    p=schedule()
    hashes=[]
    for page in range(16):
        index=(page//4)*280
        rows=[dict(index=i,sha256=f"{i:064x}") for i in range(index,index+280)]
        item=train.data.receipt(p,"u",page,rows)
        assert item["page"]==page and item["device"]=="cuda:0"
        for row in item["clips"]:
            at=row["index"]
            assert row["offset"]==p["visits"]["offsets"][page%4][at]
            if at%2:
                assert row["donor_offset"]==p["visits"]["offsets"][page%4][at-1]
            else:assert row["donor_offset"] is None
        path=tmp_path/f"features-{page}.json"
        path.write_text(json.dumps(item))
        hashes.append(train.sha(path))
        assert train.data.inventory(p,"u",tmp_path,page*140)==hashes[:-1]
        assert train.data.inventory(p,"u",tmp_path,(page+1)*140)==hashes
        assert train.data.inventory(p,"u",tmp_path,page*140+1)==hashes
    path=tmp_path/"features-9.json"
    item=train.read(path)
    item["clips"][7]["donor_offset"]+=4096
    path.write_text(json.dumps(item))
    with pytest.raises(ValueError):
        train.data.inventory(p,"u",tmp_path,1400)


@pytest.mark.parametrize("fault",["missing","reverse","short","extra","cursor","key","dtype"])
def test_reject_invalid_feature_rows(tmp_path,fault):
    p=schedule()
    rows=[dict(index=i,sha256=f"{i:064x}") for i in range(280)]
    if fault=="missing":
        with pytest.raises(ValueError):train.data.inventory(p,"u",tmp_path,1)
        return
    if fault=="reverse":rows.reverse()
    if fault=="short":rows[0]["sha256"]="bad"
    if fault=="extra":rows.append(rows[0])
    if fault=="cursor":rows[0]["index"]=4
    if fault=="key":rows[0]["unexpected"]=1
    if fault=="dtype":rows[0]["sha256"]=123
    with pytest.raises(ValueError):train.data.receipt(p,"u",0,rows)


@pytest.mark.parametrize("bad",[True,-1,2241,None,2.])
def test_invalid_cursor(tmp_path,bad):
    with pytest.raises(ValueError):train.should_save(bad)
    with pytest.raises(ValueError):train.data.inventory({},"u",tmp_path,bad)


def test_preview_never_runs_on_cpu(tmp_path,monkeypatch):
    p=dict(gpu_uuid="unavailable",stop_files=[])
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    with pytest.raises(RuntimeError):
        train.monitor.measure(p,"test",tmp_path,None,None,140,"x")
    with pytest.raises(ValueError):
        train.monitor.measure(p,"test",tmp_path,None,None,139,"x")
    assert not list(tmp_path.iterdir())
