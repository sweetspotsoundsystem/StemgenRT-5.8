"""No optimizer is allowed to initialize on CPU, even for a single update."""
import copy
import json

import pytest
import torch

from stemgenrt import stem_offsets_training as train
from stemgenrt import stem_offsets_export as export
from stemgenrt import recurrent_screen as core
from stemgenrt.specialist import SpecialistSeparator
from stemgenrt.banded import BandSeparator


def plan():
    return json.loads(json.dumps(train.CONFIG|dict(training=train.TRAINING,objective=train.RULE,
          live_contract=train.LIVE,stop_files=["STOP"],source_bindings={"test":1},
          input_bindings={"seed":1},seeds={"workers":{},"start":{}})))


def test_reconstruction_of_paired_recipe():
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
        from stemgenrt import stem_offsets_evaluation as ev
        ev.score(p,"-",tmp_path,{})
    calls = dict(new=lambda:train.trial.new(p,{}),prepare=lambda:train.data.prepare(p,"-",tmp_path,{},0),
            fit=lambda:train.fit(p,"-",tmp_path,{}),update=lambda:train.trial.update(p,{},{},{},1),
            restore=lambda:train.restore(p,{},tmp_path,"-","-","-"),
            save=lambda:train.trial.bundle(p,"-","-",{},[],[]),
            capture=lambda:train.blends.prior.raw_pair(p,{},None,None),score=score)
    with pytest.raises(RuntimeError):calls[key]()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("key",["head","workers"])
def test_rate(key):
    y = [train.rate(j,key) for j in range(1,2241)]
    peak = train.blends.prior.HEAD_RATE if key=="head" else train.blends.prior.CORE_RATE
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
    net = train.blends.earlier.private(source,seed).eval().requires_grad_(False)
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
        assert train.blends.should_save(step)
    assert all(train.blends.should_save(step-1) for step in train.REPLAYS)
    assert all(train.blends.should_save(step) for step in range(140,2241,140))
    assert all(train.blends.should_save(step) for step in range(20,2241,20))
    assert train.monitor.MARKS[-1]==train.TOTAL
    assert not train.TRAINING["select_on_preview"]
    assert train.trial.total==train.TOTAL and train.trial.replays==train.REPLAYS
    assert train.TRAINING["input_examples"]==7*train.TOTAL+4*(train.TOTAL-1)


def test_reuse_same_blends_and_assignment():
    assert train.ARMS == ("offsets",) and train.BASE == "balance"
    assert train.PREVIEW == ("release", "start", "offsets")
    assert train.trial.training_arm("offsets") == "separate"
    assert train.trial.recipe.arms == train.ARMS
    assert train.TRAINING["geometry"] == [train.blends.geometry("separate") | dict(arm="offsets")]
    assert train.TRAINING["assignment"] == train.balance.TRAINING["assignment"]
    assert train.TRAINING["balance"] == train.balance.task.config()
    assert train.TRAINING["offsets"] == train.task.config()
    assert train.TRAINING["distinct_additional_target_samples"] == 3960 * 65536
    assert train.TRAINING["initialization"] == "balance-final-ema"
    assert train.TRAINING["cumulative_updates"] == 4480
    assert train.TRAINING["input_examples"] == 24636
    assert train.TRAINING["timing_examples"] == 4*(2240-1)
    assert train.TRAINING["objective"] == "balanced-assignment-and-bass-timing"
    assert train.TRAINING["page_controls"] == ["blend_source", "assignment_source", "balance_source"]
    assert train.LIVE["delay"] == 255 and not train.LIVE["buffered_input"]
    assert train.TRAINING["require_both_page_replays"]
    assert not train.TRAINING["control_trained_here"]
    for key in ("head","workers"):
        assert all(train.rate(k,key) == train.balance.rate(k,key) for k in range(1,2241))


@pytest.mark.parametrize("arm",["extension","backing","parts","response","history","balance","assignment","shared","separate","release",None])
def test_cross_trial_weights_are_rejected(arm):
    with pytest.raises(ValueError):
        train.trial.training_arm(arm)
    with pytest.raises(ValueError):
        export.build(None,None,{arm:None},arm)
    with pytest.raises(ValueError):
        export.build(None,None,{arm:None},"offsets")
    with pytest.raises(ValueError):
        export.load_fitted({},None,"",arm)


@pytest.mark.parametrize("entry", ["optimize","apply_gradients","advance","pack"])
def test_cpu_gradient_gate_is_before_any_optimizer_access(entry):
    def touched():
        pytest.fail("CPU reached optimization")
    group = torch.nn.ModuleDict({k:torch.nn.Linear(2,2) for k in train.balance.task.GROUPS})
    value = torch.tensor(1.,requires_grad=True)
    before = train.seal(group.state_dict())
    calls = dict(optimize=lambda:train.trial.optimize(group,None,None,{},touched,2,value,value,None,None,()),
                 apply_gradients=lambda:train.trial.apply_gradients(group,None,None,{},touched),
                 advance=lambda:train.trial.advance(group,None,value,None,{},touched),
                 pack=lambda:train.balance.pack(tuple(group.parameters())))
    with pytest.raises(RuntimeError,match="CUDA"):
        calls[entry]()
    assert before == train.seal(group.state_dict()) and value.grad is None
    assert all(v.grad is None for v in group.parameters())


@pytest.mark.parametrize("name", sorted(train.TRAINING["balance"]))
def test_balance_configuration_is_frozen(name):
    p = plan()
    p["training"]["balance"][name] = None
    with pytest.raises(ValueError):
        train.settings(p)


@pytest.mark.parametrize("name", sorted(train.TRAINING["offsets"]))
def test_offset_configuration_is_frozen(name):
    p = plan()
    p["training"]["offsets"][name] = None
    with pytest.raises(ValueError):
        train.settings(p)


def matched(step):
    exposure = (*train.blends.focus.assignment(step), 1)
    code = train.blends.task.assignment(step, "separate")
    row = dict(step=step, batch=[0, 1], page=(step-1)//140,
               lr=[train.rate(step,k) for k in train.balance.task.GROUPS], exposure=exposure)
    loss = [.1]*8 + [0. if step == 1 else .6]
    if step == 1:
        log = [0.] * train.balance.task.LOG_WIDTH
    else:
        a, b = torch.eye(2).unbind()
        changed, info = train.balance.task.direction(a, b)
        movement = train.balance.task.movement(a, b, changed, changed)
        log = [*info.tolist(), *movement.tolist()] * 2
    view = dict(donor=7, mode="fade", starts=[22528, 26624, 30720])
    row.update(offsets_view=view, origin="f"*64 if step == 1 else None)
    timing = ([0.]*20 if step == 1 else
              [32., 1024., 800., 192., .2, -.1, -.2, -.3, .35, .1]+[.6]*8+[0., 61440.])
    current = copy.deepcopy(row) | dict(codes={"offsets":code}, values={"offsets":loss+log+[.2,.7]+timing})
    prior = row | dict(codes={"balance":code}, values={"balance":loss+log}, exposure=(*exposure[:2],0))
    return current, prior


@pytest.mark.parametrize("step", [1,2,140,141,1120,1121,2101,2240])
def test_step_audit(step):
    current, earlier = matched(step)
    assert len(current["values"]["offsets"]) == 55
    assert current["exposure"] != earlier["exposure"]
    train.match_step(current, earlier)
    measured = current["values"]["offsets"]
    if step > 1:
        measured[9+12+4] *= 2.
    else:
        measured[8] = 1.
    with pytest.raises((ArithmeticError, ValueError)):
        train.match_step(current, earlier)


@pytest.mark.parametrize("step", [1,2,140,141,1120,1121,2101,2240])
@pytest.mark.parametrize("issue", ["origin", "mode", "donor", "first", "second", "incoming", "choice",
                                    "role", "level", "missing", "empty", "kind", "size"])
def test_check_prefix_origin_and_address(step, issue):
    a, b = matched(step)
    view = a["offsets_view"]
    if issue == "origin":
        a["origin"] = "e"*64
    if issue == "mode":
        view["mode"] = "cut"
    if issue == "donor":
        view["donor"] += 1
    if issue in ("first", "second", "incoming"):
        view["starts"][("first", "second", "incoming").index(issue)] += 4096
    if issue in ("choice", "level", "role"):
        v = list(a["exposure"])
        v[("role", "level", "choice").index(issue)] += 1
        a["exposure"] = tuple(v)
    if issue == "missing":
        del a["offsets_view"]
    if issue == "empty":
        del a["origin"]
    if issue == "kind":
        view["donor"] = float(view["donor"])
    if issue == "size":
        a["exposure"] = a["exposure"][:2]
    with pytest.raises(ArithmeticError):
        train.match_step(a, b)


@pytest.mark.parametrize("issue", ["batch","page","lr","exposure","step","code","missing","unknown",
                                    "head_gradient","worker_gradient","nan","short","negative","prior"])
def test_later_control_perturbations(issue):
    a,b = matched(141)
    v = a["values"]["offsets"]
    if issue in ("batch","page","lr","exposure","step"):a[issue] = 2
    if issue == "code":a["codes"]["offsets"] = None
    if issue == "missing":a["values"] = {}
    if issue == "unknown":a["values"]["old"] = v
    if issue == "head_gradient":v[6] = 0.
    if issue == "worker_gradient":v[7] = -1.
    if issue == "nan":v[3] = float("nan")
    if issue == "short":v.pop()
    if issue == "negative":v[8] = -.1
    if issue == "prior":b["values"]["balance"].pop()
    with pytest.raises(ArithmeticError):
        train.match_step(a,b)


@pytest.mark.parametrize("page", range(16))
@pytest.mark.parametrize("changed", ["balance_source", "assignment_source", "blend_source"])
def test_all_reference_pages_are_mandatory(tmp_path,page,changed):
    name = f"features-{page}.json"
    base = dict(page=page,clips=[dict(index=0,sha256="x",offset=1408)])
    new = tmp_path/"records"
    new.mkdir()
    (new/name).write_text(json.dumps(base|dict(plan_sha256="new")))
    p = dict(input_bindings={})
    for key in ("balance_source","assignment_source","blend_source"):
        old = tmp_path/key/"records"
        old.mkdir(parents=True)
        (old/name).write_text(json.dumps(base|dict(plan_sha256=key)))
        p[key] = dict(path=str(old.parent/"experiment-plan.json"),sha256=key)
        p["input_bindings"][str(old/name)] = train.sha(old/name)
    train.match_page(p,"new",new,page)
    path = tmp_path/changed/"records"/name
    perturbed = json.loads(path.read_text())
    perturbed["clips"][0]["offset"] += 1
    path.write_text(json.dumps(perturbed))
    with pytest.raises(ValueError):
        train.match_page(p,"new",new,page)
    p["input_bindings"][str(path)] = train.sha(path)
    with pytest.raises(ArithmeticError):
        train.match_page(p,"new",new,page)


@pytest.mark.parametrize("change", ["student","moving","both","endpoint","unbound"])
def test_initial_parameters_from_full_final_average(tmp_path, change):
    path = tmp_path/"records/endpoint.json"
    path.parent.mkdir()
    student = torch.nn.ModuleDict({k:torch.nn.Linear(2,2) for k in ("head","workers")})
    moving = copy.deepcopy(student)
    sha = train.checkpoint.state_sha256(student.state_dict())
    path.write_text(json.dumps({"ema":{"balance":sha}}))
    p = dict(balance_source=dict(path=str(tmp_path/"experiment-plan.json")),
             input_bindings={str(path):train.sha(path)})
    assert train.fingerprint(p, student, moving) == sha
    if change in ("student","both"):
        student["head"] = torch.nn.Linear(3,2)
    if change in ("moving","both"):
        moving["workers"] = torch.nn.Linear(2,3)
    if change == "endpoint":
        path.write_text(json.dumps({"ema":{"balance":"bad"}}))
    if change == "unbound":
        p["input_bindings"] = {}
    with pytest.raises((ValueError, ArithmeticError)):
        train.fingerprint(p, student, moving)


def test_earlier_settings_do_not_accept_new_stage():
    p = plan()
    from stemgenrt import stem_history_training as history
    from stemgenrt import stem_parts_training as parts
    from stemgenrt import stem_backing_training as backing
    from stemgenrt import stem_extension_training as control
    for trial in (train.blends,train.assignment,train.balance,history,parts,backing,control):
        with pytest.raises(ValueError):
            trial.settings(p)


@pytest.mark.parametrize("step", [1, 2, 141])
def test_assignment_receives_exactly_its_original_seven_rows(step):
    audio = torch.zeros(7, 2, train.task.STOP)
    t = torch.zeros(2, 4, 2, train.task.STOP)
    stereo, details = train.task.training_batch(audio, t, step)
    y = torch.zeros(len(stereo), 4, 2, train.task.TARGET)
    ordinary = t[..., train.task.PRE:]
    if step > 1:
        y[7:, 0, 0, 1200] = 1.
    rows, extra, values = train.task.additional(y, ordinary, details, step)
    assert rows.shape == (7, 4, 2, train.task.TARGET)
    assert rows.data_ptr() == y.data_ptr()
    term, assigned = train.assignment.assignment_term(y.new_zeros(()), rows, ordinary, ordinary, step)
    assert term.item() == assigned.item() == 0.
    assert (extra is None if step == 1 else extra.item() > 0.)
    train.task.check_log(step, 0, [0., 0.]+values)
    if step > 1:
        with pytest.raises(ValueError):
            train.assignment.assignment_term(y.new_zeros(()), y, ordinary, ordinary, step)
