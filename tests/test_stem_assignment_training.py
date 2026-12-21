"""No optimizer is allowed to initialize on CPU, even for a single update."""
import copy
import json

import pytest
import torch

from stemgenrt import stem_assignment_training as train
from stemgenrt import stem_assignment_export as export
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
    assert train.TOTAL==2240 and train.REPLAYS==(2,141,1121,2101) and train.INTERVAL==20
    assert train.CONFIG["optimizer_updates"]==2240 and train.CONFIG["repeated_updates"]==4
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
        from stemgenrt import stem_assignment_evaluation as ev
        ev.score(p,"-",tmp_path,{})
    calls = dict(new=lambda:train.trial.new(p,{}),prepare=lambda:train.data.prepare(p,"-",tmp_path,{},0),
            fit=lambda:train.fit(p,"-",tmp_path,{}),update=lambda:train.trial.update(p,{},{},{},1),
            restore=lambda:train.restore(p,{},tmp_path,"-","-","-"),
            save=lambda:train.trial.bundle(p,"-","-",{},[],[]),
            capture=lambda:train.control.prior.raw_pair(p,{},None,None),score=score)
    with pytest.raises(RuntimeError):calls[key]()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("key",["head","workers"])
def test_rate(key):
    y = [train.rate(j,key) for j in range(1,2241)]
    peak = train.control.prior.HEAD_RATE if key=="head" else train.control.prior.CORE_RATE
    assert y[79]==pytest.approx(peak) and y[-1]==pytest.approx(.1*peak)
    assert all(v>u for u,v in zip(y[:79],y[1:80]))
    assert all(v<u for u,v in zip(y[79:],y[80:]))
    for i in (True,0,2241,2.):
        with pytest.raises(ValueError):train.rate(i,key)


def peers():
    result = {k:SpecialistSeparator(source=k) for k in ("drums","bass")}
    result["vocals"] = BandSeparator()
    return {k:v.requires_grad_(False).eval() for k,v in result.items()}


@pytest.mark.parametrize("arm",train.ARMS)
@torch.no_grad()
def test_full_checkpoint_round_trip(arm):
    source = peers()
    seed = core.model.base.StemAttentionRemix("joint").eval().requires_grad_(False)
    before = train.seal(torch.nn.ModuleDict(source).state_dict())
    net = train.control.earlier.private(source,seed).eval().requires_grad_(False)
    weights = {arm:net.state_dict()}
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
        assert train.control.should_save(step)
    assert all(train.control.should_save(step-1) for step in train.REPLAYS)
    assert all(train.control.should_save(step) for step in range(140,2241,140))
    assert all(train.control.should_save(step) for step in range(20,2241,20))
    assert train.monitor.MARKS[-1]==train.TOTAL
    assert not train.TRAINING["select_on_preview"]
    assert train.trial.total==train.TOTAL and train.trial.replays==train.REPLAYS
    assert train.TRAINING["input_examples"]==7*train.TOTAL


def test_one_fitted_arm_against_unchanged_previous_arm():
    assert train.ARMS == ("assignment",) and train.BASE == "separate"
    assert train.PREVIEW == ("release", "start", "assignment")
    assert train.trial.training_arm("assignment") == "separate"
    with pytest.raises(ValueError):
        train.trial.training_arm("separate")
    assert train.trial.recipe.arms == train.ARMS
    assert train.TRAINING["geometry"][0] == train.control.geometry("separate") | dict(arm="assignment")
    assert train.control.trial.training_arm("shared") == "shared"
    for key in ("head", "workers"):
        assert all(train.rate(k,key) == train.control.rate(k,key) for k in range(1,2241))
    assert not train.TRAINING["control_trained_here"]


@pytest.mark.parametrize("name", sorted(train.TRAINING["assignment"]))
def test_assignment_configuration_is_frozen(name):
    p = plan()
    p["training"]["assignment"][name] = None
    with pytest.raises(ValueError):
        train.settings(p)


def matched(step):
    arm = train.BASE
    exposure = (*train.control.focus.assignment(step), 1)
    code = train.control.task.assignment(step, arm)
    row = dict(step=step, batch=[0, 1], page=(step-1)//140,
               lr=[train.rate(step,k) for k in ("head","workers")], exposure=exposure)
    first = [.1]*8
    return (row | dict(codes={"assignment":code}, values={"assignment":first+[0. if step == 1 else .6]}),
            row | dict(codes={arm:code}, values={arm:first}))


@pytest.mark.parametrize("step", [1,2,140,141,1120,1121,2101,2240])
def test_register_exact_control(step):
    current, earlier = matched(step)
    train.match_step(current, earlier)
    if step > 1:
        current["values"]["assignment"][0] += .25
        train.match_step(current, earlier)


@pytest.mark.parametrize("issue", ["batch","page","lr","exposure","step","code","missing","objective",
                                    "head_gradient","worker_gradient","cost","nan","short","negative"])
def test_control_perturbations(issue):
    a, b = matched(1)
    if issue in ("batch","page","lr","exposure","step"):a[issue] = 2
    if issue == "code":a["codes"]["assignment"] = (1,0,(0,0,0,0))
    if issue == "missing":a["values"] = {}
    if issue == "objective":a["values"]["assignment"][0] += .01
    if issue == "head_gradient":a["values"]["assignment"][-3] += 1.e-8
    if issue == "worker_gradient":a["values"]["assignment"][-2] += 1.e-8
    if issue == "cost":a["values"]["assignment"][-1] += .01
    if issue == "nan":a["values"]["assignment"][3] = float("nan")
    if issue == "short":a["values"]["assignment"].pop()
    if issue == "negative":a["values"]["assignment"][-1] = -.1
    with pytest.raises(ArithmeticError):
        train.match_step(a,b)


@pytest.mark.parametrize("page", range(16))
def test_only_the_plan_digest_can_change_in_training_data(tmp_path,page):
    old = tmp_path/"old"/"records"
    new = tmp_path/"new"/"records"
    old.mkdir(parents=True)
    new.mkdir(parents=True)
    name = f"features-{page}.json"
    before = dict(plan_sha256="one",page=page,clips=[dict(index=0,sha256="x",offset=1408)])
    after = copy.deepcopy(before) | dict(plan_sha256="two")
    (old/name).write_text(json.dumps(before))
    (new/name).write_text(json.dumps(after))
    p = dict(blend_source=dict(path=str(old.parent/"experiment-plan.json"),sha256="one"),
             input_bindings={str(old/name):train.sha(old/name)})
    train.match_page(p,"two",new,page)
    after["clips"][0]["offset"] += 1
    (new/name).write_text(json.dumps(after))
    with pytest.raises(ArithmeticError):
        train.match_page(p,"two",new,page)
    (old/name).write_text(json.dumps(after))
    with pytest.raises(ValueError):
        train.match_page(p,"two",new,page)


def test_only_ordinary_and_blend_waveforms_receive_the_new_gradient():
    g = torch.Generator().manual_seed(342)
    y = torch.randn(7,4,2,4096,generator=g,requires_grad=True)
    x,t = [torch.randn(2,4,2,4096,generator=g) for _ in range(2)]
    original = torch.tensor(2.)
    assert train.control.trial.augment(original,y,x,t,2) == (original,[])
    total, auxiliary = train.trial.augment(original,y,x,t,1)
    assert total is original and auxiliary == [0.]
    total, auxiliary = train.trial.augment(original,y,x,t,2)
    reference = train.task.objective(torch.stack((y[0],y[2],y[4],y[5])),torch.cat((x,t)))
    assert float(reference.detach()) == auxiliary[0] > 0.
    torch.testing.assert_close(total, original + train.task.WEIGHT*reference)
    derivative, = torch.autograd.grad(total,y)
    assert torch.isfinite(derivative).all()
    assert not torch.count_nonzero(derivative[[1,3,6]])
    assert all(derivative[k].norm() > 0 for k in (0,2,4,5))


@pytest.mark.parametrize("step", [0,True,2241,None,9.])
def test_invalid_assignment_cursor(step):
    y = torch.zeros(7,4,2,4096)
    with pytest.raises(ValueError):
        train.assignment_term(y.new_zeros(()),y,y[:2],y[:2],step)
