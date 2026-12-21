"""No optimizer is allowed to initialize on CPU, even for a short study."""
import copy
import json

import pytest
import torch

from stemgenrt import recurrent_screen_training as train
from stemgenrt import recurrent_screen_export as export
from stemgenrt import recurrent_screen as core
from stemgenrt.specialist import SpecialistSeparator
from stemgenrt.banded import BandSeparator


def plan():
    return json.loads(json.dumps(train.CONFIG|dict(training=train.TRAINING,objective=train.RULE,
          live_contract=train.LIVE,stop_files=["STOP"],source_bindings={"test":1},
          input_bindings={"seed":1},seeds={"workers":{},"start":{}})))


def test_reconstruction_of_exact_recipe():
    p = plan()
    train.settings(p)
    assert train.TOTAL==140 and train.REPLAYS==(2,71) and train.INTERVAL==10
    assert train.CONFIG["optimizer_updates"]==560 and train.CONFIG["repeated_updates"]==8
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
        from stemgenrt import recurrent_screen_evaluation as ev
        ev.score(p,"-",tmp_path,{})
    calls = dict(new=lambda:train.new(p,{}),prepare=lambda:train.prepare(p,{}),
            fit=lambda:train.fit(p,"-",tmp_path,{}),update=lambda:train.update(p,{},{},{},1),
            restore=lambda:train.restore(p,{},tmp_path,"-","-","-"),
            save=lambda:train.bundle(p,"-","-",{},[],[]),
            capture=lambda:train.raw_pair(p,{},None,None),score=score)
    with pytest.raises(RuntimeError):calls[key]()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("key",["head","recurrent"])
def test_rate(key):
    y = [train.rate(j,key) for j in range(1,141)]
    peak = train.HEAD_RATE if key=="head" else train.CORE_RATE
    assert y[9]==peak and y[-1]==pytest.approx(.1*peak)
    assert all(v>u for u,v in zip(y[:9],y[1:10]))
    assert all(v<u for u,v in zip(y[9:],y[10:]))
    for i in (True,0,141,2.):
        with pytest.raises(ValueError):train.rate(i,key)


def peers():
    result = {k:SpecialistSeparator(source=k) for k in ("drums","bass")}
    result["vocals"] = BandSeparator()
    return {k:v.requires_grad_(False).eval() for k,v in result.items()}


@pytest.mark.parametrize("arm",core.ARMS)
@torch.no_grad()
def test_rebuild_exact_live_weights_from_checkpoint(arm):
    source = peers()
    original = train.seal(core.recurrent(source).state_dict())
    net = torch.nn.ModuleDict({"head":core.model.BandStateRemix(core.route(arm))})
    if arm=="joint":
        net["recurrent"] = copy.deepcopy(core.recurrent(source))
        for t in net["recurrent"].parameters():t.add_(.002)
    data = {k:{} for k in core.ARMS}
    data[arm] = net.state_dict()
    model = core.live_model(source,arm,*export.components(source,data,arm))
    ref = train.seal(core.recurrent(model.peers).state_dict())
    assert (ref!=original)==(arm=="joint")
    assert train.seal(core.recurrent(source).state_dict())==original
    assert train.seal(model.adapter.state_dict())==train.seal(net["head"].state_dict())
    assert not model.training and not any(t.requires_grad for t in model.parameters())
    data[arm].pop(next(iter(data[arm])))
    with pytest.raises(RuntimeError):export.components(source,data,arm)


def test_recovery_refuses_different_plan_bytes(tmp_path):
    p = plan()
    records = tmp_path/"records"
    records.mkdir()
    (tmp_path/"experiment-plan.json").write_text(json.dumps(p))
    with pytest.raises(ValueError):export.load_fitted(p,records,"0"*64,"joint")
    assert not list(records.iterdir())
