"""No optimizer is allowed to initialize on CPU, even for a short study."""
import copy
import json

import pytest
import torch

from stemgenrt import latent_exchange_training as train
from stemgenrt import latent_exchange_export as export
from stemgenrt import recurrent_screen as core, latent_exchange as task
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
    assert train.CONFIG["optimizer_updates"]==280 and train.CONFIG["repeated_updates"]==4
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
        from stemgenrt import latent_exchange_evaluation as ev
        ev.score(p,"-",tmp_path,{})
    calls = dict(new=lambda:train.new(p,{}),prepare=lambda:train.prepare(p,{}),
            fit=lambda:train.fit(p,"-",tmp_path,{}),update=lambda:train.update(p,{},{},{},1),
            restore=lambda:train.restore(p,{},tmp_path,"-","-","-"),
            save=lambda:train.bundle(p,"-","-",{},[],[]),
            capture=lambda:train.prior.raw_pair(p,{},None,None),score=score)
    with pytest.raises(RuntimeError):calls[key]()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("key",["head","workers","bridge"])
def test_rate(key):
    y = [train.rate(j,key) for j in range(1,141)]
    peak = train.prior.HEAD_RATE if key=="head" else train.prior.CORE_RATE
    if key=="bridge":peak=train.BRIDGE_RATE
    assert y[9]==pytest.approx(peak) and y[-1]==pytest.approx(.1*peak)
    assert all(v>u for u,v in zip(y[:9],y[1:10]))
    assert all(v<u for u,v in zip(y[9:],y[10:]))
    for i in (True,0,141,2.):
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
    net = task.private(source,seed,arm).eval().requires_grad_(False)
    for v in net.parameters():v.add_(.0001)
    expected = net.state_dict()
    old = task.private(source,seed,arm).state_dict()
    weights = {k:(expected if k==arm else old) for k in train.ARMS}
    result = export.build(source,seed,weights,arm)
    assert train.seal(torch.nn.ModuleDict(source).state_dict())==before
    assert not result.training and not any(v.requires_grad for v in result.parameters())
    for k in source:
        assert result.peers[k] is not source[k]
        assert train.seal(result.peers[k].state_dict())==train.seal(net["workers"][k].state_dict())
    assert train.seal(result.adapter.head.state_dict())==train.seal(net["head"].state_dict())
    assert train.seal(result.adapter.bridge.state_dict())==train.seal(net["bridge"].state_dict())
    assert result.adapter.arm==arm
    assert result.algorithmic_latency_samples==255
    with pytest.raises(ValueError):export.build(source,seed,weights,"joint")
    incomplete = copy.copy(weights[arm])
    del incomplete[next(k for k in incomplete if "bridge.receive" in k)]
    with pytest.raises(RuntimeError):export.build(source,seed,weights|{arm:incomplete},arm)


def make_assignments():
    names = task.paired.SOURCES
    rows,order = [],[]
    for i in range(140):
        x,y = 2*i,2*i+1
        order.append([x,y])
        rows.append(dict(artist=1,view=names[i%4]+"_solo",donor=None))
        rows.append(dict(artist=2,view="cut",donor=x))
    return dict(order=order,schedule=rows)


@pytest.mark.parametrize("fault",["artist","role","type","duplicate","empty","control","length"])
def test_all_assignments_are_matched(fault):
    p = make_assignments()
    assert len(train.assignments(p))==140
    if fault=="artist":p["schedule"][0]["artist"]=2
    if fault=="role":p["schedule"][0]["view"]="bass_skip"
    if fault=="type":p["schedule"][1]["view"]="solo"
    if fault=="control":p["schedule"][1]["donor"]=None
    if fault=="duplicate":p["order"][0]=p["order"][1]
    if fault=="empty":p["order"]=[]
    if fault=="length":p["schedule"].pop()
    with pytest.raises(ValueError):train.assignments(p)


def test_identical_initialization_with_different_contact_masks():
    source = peers()
    seed = core.model.base.StemAttentionRemix("joint").eval().requires_grad_(False)
    groups = {}
    for k in task.ARMS:
        groups[k] = train.trial.initialize(source,seed,k,groups)
        train.trial.inspect(groups[k],k)
        assert train.trial.loss_arm(k)=="response"
    assert train.seal(groups["self"].state_dict())==train.seal(groups["cross"].state_dict())
    for n in train.trial.groups:
        shared = zip(groups["self"][n].parameters(),groups["cross"][n].parameters(),strict=True)
        assert all(a.data_ptr()!=b.data_ptr() and torch.equal(a,b) for a,b in shared)
    for i in range(3):
        attr = f"allowed_{i}"
        assert not torch.equal(getattr(groups["self"]["bridge"],attr),getattr(groups["cross"]["bridge"],attr))
    with pytest.raises(ValueError):train.trial.loss_arm("local")
    with pytest.raises(ValueError):train.rate(1,"recurrent")


def test_mask_intervention_only_changes_communication():
    from stemgenrt.latent_exchange_evaluation import masked
    source = peers()
    seed = core.model.base.StemAttentionRemix("joint").eval().requires_grad_(False)
    group = task.private(source,seed,"cross").eval().requires_grad_(False)
    for layer in group["bridge"].receive:layer.weight.fill_(.2)
    cross = task.assemble(group,"cross")
    rng = torch.random.get_rng_state().clone()
    ctrl = masked(cross)
    assert ctrl.adapter.arm=="self" and cross.adapter.arm=="cross"
    assert torch.equal(torch.random.get_rng_state(),rng)
    assert train.seal(ctrl.state_dict())==train.seal(cross.state_dict())
    x = torch.randn(1,2,128)
    states = cross.initial_state(1)
    states[1][0].fill_(.3)
    a = ctrl.process_inline(x,*states)
    b = cross.process_inline(x,*states)
    assert not torch.equal(a[1][6][1],b[1][6][1])
    assert torch.equal(a[1][6][0],b[1][6][0])
    with pytest.raises(ValueError):masked(ctrl)
