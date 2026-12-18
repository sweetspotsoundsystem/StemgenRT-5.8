"""CUDA-only paired screen of joint recurrent training under the live stereo contract."""
import argparse
import copy
from functools import partial
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from . import checkpoint, live_visits, rhythm_frozen
from . import recurrent_screen as core
from . import band_state_remix_training as base
from . import specialist_exchange_training as engine
from . import mask_competition_data as media
from .peer_readout_training import read, record_lock, save, sha

ARMS = core.ARMS
DEV = core.data.DEVICE
TOTAL = 140
REPLAYS = (2,71)
PAGE = 1
INTERVAL = 10
HEAD_RATE = .0003
CORE_RATE = .00006
RAMP = 10
DECAY = .95
RECIPE = SimpleNamespace(arms=ARMS,steps=TOTAL,schema=core.SCHEMA)
RULE = dict(minimum_gain_db=.2,comparison="start",control="aligned",
            minimum_core_gain_db=.05,minimum_lower_db=0.,allowed_stem_loss_db=.05,
            maximum_transition_loss_db=.05,maximum_control_loss_db=.1,
            maximum_shortlist=1,screen_only=True,stretch_error_ratio=.01)
CONFIG = dict(schema=core.SCHEMA,seed=core.data.SEED,fit_device="cuda",score_device="cuda",
              batch_size=2,optimizer_updates=len(ARMS)*TOTAL,updates_per_arm=TOTAL,
              repeated_updates=len(ARMS)*len(REPLAYS),analytic_fits=0,arms=list(ARMS),
              primary="joint",control="aligned",models_frozen=False,reset_after_seek=True,
              parent_hashes=core.data.RELEASE)
TRAINING = dict(page=PAGE,updates=TOTAL,artists=70,songs=109,ordinary_excerpts=280,
                input_examples=560,paired_examples=280,replay=list(REPLAYS),save_interval=INTERVAL,
                optimizer="AdamW",head_peak=HEAD_RATE,recurrent_peak=CORE_RATE,ramp=RAMP,
                end_fraction=.1,weight_decay=.001,betas=[.9,.99],eps=1.e-8,clip=.5,
                ema=DECAY,endpoint="final_ema",recurrent_layers=list(core.FAMILIES),
                history_hops=core.PRE//core.H,gradient_hops=(core.N+core.PRE)//core.H,
                geometry=[core.specification(k) for k in ARMS],
                objective="joint-moving-fader",loss_settings={k:base.TRAINING[k] for k in (
                    "spectral_fraction","natural_weight","relative_floor","fft","isolation_time_floor",
                    "isolation_batch_index","moving_groups","overrun_weight","huber_free",
                    "huber_width","dry_power_floor","interval_samples","contrast_fraction_natural")})
LIVE = dict(hop=128,rate=44100,delay=255,alignment=127,added_delay=0,buffered_input=False,
            raw_alignment=128,inline="embedded")
require_cuda = core.data.require_cuda
seal = engine.seal
checked = partial(engine.checked,recipe=RECIPE)


def material(previous):
    """The same 140 updates from the second visit to all 70 training artists."""
    fresh,shard = live_visits.plan_for_page(previous,PAGE)
    order = previous["order"][PAGE*TOTAL:(PAGE+1)*TOTAL]
    rows = fresh["schedule"][:2*TOTAL]
    if (shard!=0 or len(order)!=TOTAL or len({r["id"] for r in rows})!=109
            or len({r["artist"] for r in rows})!=70
            or any(rows[i]["donor"] is not None or rows[j]["donor"] is None for i,j in order)):
        raise ValueError("Unexpected matched training material")
    return dict(schedule=rows,order=order)


def settings(p):
    expected = CONFIG|dict(training=TRAINING,objective=RULE,live_contract=LIVE)
    if (not isinstance(p,dict) or any(p.get(k)!=v for k,v in expected.items())
            or seal({k:p[k] for k in expected})!=seal(expected)
            or p.get("identity_check_only") or not p.get("stop_files") or not p.get("source_bindings")
            or not p.get("input_bindings") or set(p.get("seeds",{}))!=set(core.SEEDS)):
        raise ValueError("Expected the registered joint recurrent screen")


def validate(p):
    settings(p)
    for pin in [p["visit_source"],*p["seeds"].values()]:
        if (set(pin)!={"path","sha256"} or sha(pin["path"])!=pin["sha256"]
                or p["input_bindings"].get(pin["path"])!=pin["sha256"]):
            raise ValueError("Missing matched parent")
    previous = read(p["visit_source"]["path"])
    same = ("models","fit_songs","manifest","held","pairs","excluded","forbidden_artists",
            "authorization","training_runtime","gpu_uuid","warmup_samples","scored_samples")
    if (any(p[k]!=previous[k] for k in same)
            or any(p[key]!=value for key,value in material(previous).items())
            or (p["warmup_samples"],p["scored_samples"])!=(core.WARM,core.N)):
        raise ValueError("The passages, order or runtime changed")
    for key in ("source_bindings","input_bindings"):
        for name,digest in p[key].items():
            if sha(name)!=digest:
                raise ValueError("Bound file changed: "+name)


def raw_pair(p,peers,dry,target):
    require_cuda(p)
    if (torch.is_inference_mode_enabled() or dry.shape!=(2,2,core.WARM+core.N)
            or target.shape!=(2,4,2,core.WARM+core.N) or any(t.device!=DEV
            or t.dtype!=torch.float32 or t.requires_grad or not torch.isfinite(t).all()
            for t in (dry,target))):
        raise ValueError("Two matched stereo views with fixed references required")
    return dry.contiguous(),target.contiguous()


def prepare(p,peers):
    require_cuda(p)
    return media.prepare(p,peers,0,capture_fn=raw_pair)


def rate(step,group):
    if type(step) is not int or not 1<=step<=TOTAL or group not in ("head","recurrent"):
        raise ValueError("Unknown training group or step")
    peak = HEAD_RATE if group=="head" else CORE_RATE
    if step<=RAMP:
        return peak*(step/RAMP)
    t = (step-RAMP)/(TOTAL-RAMP)
    return peak*(.55+.45*math.cos(math.pi*t))


def new(p,peers):
    require_cuda(p)
    core.data.verify_parents(peers)
    start = core.seed_head(p,"start",DEV)
    trainable = copy.deepcopy(peers)
    recurrent = core.recurrent(trainable).requires_grad_(True).train()
    students,ema,opts = {},{},{}
    for arm in ARMS:
        require_cuda(p)
        head = core.initial_head(start,arm)
        group = nn.ModuleDict({"head":head})
        if arm=="joint":
            group["recurrent"] = recurrent
        if any(t.device!=DEV or not t.requires_grad for t in group.parameters()):
            raise ValueError("Missing trainable CUDA parameter")
        students[arm] = group
        ema[arm] = copy.deepcopy(group).eval().requires_grad_(False)
        groups = [dict(params=list(net.parameters()),lr=rate(1,k)) for k,net in group.items()]
        opts[arm] = torch.optim.AdamW(groups,betas=tuple(TRAINING["betas"]),
            eps=TRAINING["eps"],weight_decay=TRAINING["weight_decay"],foreach=False,capturable=True)
    if len({seal(v["head"].state_dict()) for v in students.values()})!=1:
        raise ArithmeticError("Nonidentical initial heads")
    return students,ema,opts,trainable


def verify_opt(optimizer,group,step):
    params = list(group.parameters())
    if (type(optimizer) is not torch.optim.AdamW or len(optimizer.param_groups)!=len(group)
            or set(optimizer.state)!=(set(params) if step else set())
            or any(t.device!=DEV or not t.requires_grad for t in params)):
        raise ValueError("Optimizer does not own the intended GPU tensors")
    for (k,net),options in zip(group.items(),optimizer.param_groups,strict=True):
        if ([id(v) for v in options["params"]]!=[id(v) for v in net.parameters()]
                or not options["capturable"] or options["foreach"] is not False
                or options["betas"]!=tuple(TRAINING["betas"]) or options["eps"]!=TRAINING["eps"]
                or options["weight_decay"]!=TRAINING["weight_decay"]
                or options["lr"]!=rate(max(step,1),k)):
            raise ValueError("Optimizer settings or effective learning rates changed")
    for x,row in optimizer.state.items():
        if (set(row)!={"step","exp_avg","exp_avg_sq"} or row["step"].device!=DEV
                or float(row["step"])!=step or any(v.dtype!=torch.float32 or v.device!=DEV
                or v.shape!=x.shape or not torch.isfinite(v).all() for v in (row["exp_avg"],row["exp_avg_sq"]))
                or (row["exp_avg_sq"]<0).any()):
            raise ArithmeticError("Invalid CUDA optimizer state")


def bundle(p,h,key,systems,history,replays):
    require_cuda(p)
    students,ema,opts,trained = systems
    if any(x is not y for x,y in zip(core.recurrent(trained).parameters(),
            students["joint"]["recurrent"].parameters(),strict=True)):
        raise ArithmeticError("Recurrent updates did not reach the active worker")
    for arm in ARMS:
        verify_opt(opts[arm],students[arm],len(history))
        for modules in (students[arm],ema[arm]):
            core.check_branch(arm,modules["head"])
            if arm=="joint":core.check_branch("recurrent",modules["recurrent"])
    state = dict(schema=core.SCHEMA,plan_sha256=h,parents=core.data.RELEASE,cache=key,
                 runtime=p["training_runtime"],backend=checkpoint._backend_state(),rng=checkpoint._rng_state(),
                 step=len(history),history=history,replays=replays,student={k:m.state_dict() for k,m in students.items()},
                 ema={k:m.state_dict() for k,m in ema.items()},adam={k:o.state_dict() for k,o in opts.items()})
    state = checkpoint._cpu_tree(state)
    return dict(contents=state,sha256=seal(state))


def restore(p,peers,path,digest,h,key):
    require_cuda(p)
    state = checked(path,digest,h)
    if (state["cache"]!=key or state["runtime"]!=p["training_runtime"]
            or state["backend"]!=checkpoint._backend_state()
            or [x["batch"] for x in state["history"]]!=p["order"][:state["step"]]
            or [x["step"] for x in state["replays"]]!=[s for s in REPLAYS if s<=state["step"]]):
        raise ValueError("Recovery inputs, cursor or runtime changed")
    systems = new(p,peers)
    students,ema,opts,_ = systems
    for k in ARMS:
        students[k].load_state_dict(state["student"][k],strict=True)
        ema[k].load_state_dict(state["ema"][k],strict=True)
        opts[k].load_state_dict(state["adam"][k])
        verify_opt(opts[k],students[k],state["step"])
    checkpoint._restore_rng(state["rng"],state["backend"])
    rebuilt = bundle(p,h,key,systems,state["history"],state["replays"])
    if rebuilt["sha256"]!=seal(state):
        raise ArithmeticError("Restoring the training state changed its contents")
    return systems,state["history"],state["replays"]


def update(p,peers,cache,systems,step):
    require_cuda(p)
    if type(step) is not int or not 1<=step<=TOTAL:
        raise ValueError("Invalid screen cursor")
    indices = p["order"][step-1]
    x,t = (torch.cat(items) for items in zip(*(cache[i] for i in indices),strict=True))
    if (x.shape!=(4,2,core.WARM+core.N) or t.shape!=(4,4,2,core.WARM+core.N)
            or any(v.device!=DEV or v.requires_grad or v.is_inference() for v in (x,t))):
        raise RuntimeError("Every example must be on the registered GPU")
    guard = partial(require_cuda,p)
    with torch.no_grad():
        fixed = core.context(peers,x,core.WARM,guard)
        target = base.targets(core.refine(fixed,None,"release"),t[...,core.WARM:],x[...,core.WARM:])
    students,ema,opts,trained = systems
    first,values = None,{}
    for arm in ARMS:
        guard()
        branch,opt = students[arm],opts[arm]
        if any(param.device!=DEV for param in branch.parameters()):
            raise RuntimeError("Optimizer storage left CUDA")
        for key,g in zip(branch.keys(),opt.param_groups,strict=True):
            g["lr"] = rate(step,key)
        opt.zero_grad(set_to_none=True)
        # Only the fourth branch changes its workers. It must rerun warm-up
        # and recurrent inference using its own latest weights on every batch.
        rows = core.context(trained,x,core.WARM,guard) if arm=="joint" else fixed
        y = core.refine(rows,branch["head"],arm)
        if step==1:
            if first is None:first = y.detach()
            torch.testing.assert_close(y.detach(),first,rtol=2.e-4,atol=2.e-5)
        value,natural,control = base.objective(y,target,"joint")
        if not torch.isfinite(value):
            raise ArithmeticError("Invalid loss")
        value.backward()
        norms = []
        for net in branch.values():
            if any(t.grad is None or t.grad.device!=DEV for t in net.parameters()):
                raise RuntimeError("Disconnected or misplaced gradient")
            norm = nn.utils.clip_grad_norm_(net.parameters(),TRAINING["clip"],
                    error_if_nonfinite=True,foreach=False)
            if not norm>0:
                raise ArithmeticError("Empty gradient group")
            norms.append(float(norm))
        if any(t.grad is not None for child in peers.values() for t in child.parameters()):
            raise ArithmeticError("The shared baseline was modified")
        guard()
        opt.step()
        with torch.no_grad():
            for moving,current in zip(ema[arm].parameters(),branch.parameters(),strict=True):
                moving.lerp_(current,1.-DECAY)
        values[arm] = [float(v.detach()) for v in (value,natural,control)]+norms
        del rows,y,value,natural,control
    return dict(step=step,batch=indices,lr=[rate(step,k) for k in ("head","recurrent")],values=values)


def fit(p,h,out,peers):
    require_cuda(p)
    if (out/"endpoint.json").exists():
        raise ValueError("This endpoint is already complete")
    cache,clips = prepare(p,peers)
    receipt = dict(plan_sha256=h,device="cuda:0",page=PAGE,clips=clips,sha256=seal(clips))
    info = out/"features-0.json"
    if info.exists():
        if read(info)!=receipt:raise ArithmeticError("Different inputs on recovery")
    else:
        save(info,receipt)
    key = sha(info)
    state = out/"recovery.pt"
    if state.exists():
        systems,history,replays = restore(p,peers,state,sha(state),h,key)
    else:
        systems,history,replays = new(p,peers),[],[]
    for step in range(len(history)+1,TOTAL+1):
        require_cuda(p)
        row = update(p,peers,cache,systems,step)
        history.append(row)
        if step in REPLAYS:
            saved = out/f"before-{step}.pt"
            test,trace,prior = restore(p,peers,saved,sha(saved),h,key)
            test_row = update(p,peers,cache,test,step)
            trace.append(test_row)
            a = bundle(p,h,key,systems,history,replays)
            b = bundle(p,h,key,test,trace,prior)
            if b["sha256"]!=a["sha256"] or test_row!=row:
                raise ArithmeticError("Replayed GPU transition changed its result")
            replays.append(dict(step=step,checkpoint=sha(saved),after=a["sha256"]))
            del test,a,b,trace
        if step%INTERVAL==0 or step+1 in REPLAYS or step in REPLAYS or step==TOTAL:
            require_cuda(p)
            core.data.verify_parents(peers)
            doc = bundle(p,h,key,systems,history,replays)
            if step+1 in REPLAYS:
                checkpoint._atomic_save(out/f"before-{step+1}.pt",doc)
            checkpoint._atomic_save(state,doc)
            print("Completed",step,[(k,round(v[0],6)) for k,v in row["values"].items()],
                  "peak",torch.cuda.max_memory_allocated(),flush=True)
    require_cuda(p)
    prev = checked(state,sha(state),h)
    if (prev["step"]!=TOTAL or [r["step"] for r in replays]!=list(REPLAYS)
            or prev["replays"]!=replays or prev["cache"]!=key
            or [x["batch"] for x in prev["history"]]!=p["order"]):
        raise ArithmeticError("Incomplete matched training")
    endpoint = dict(plan_sha256=h,parents=core.data.RELEASE,device="cuda:0",gpu_uuid=p["gpu_uuid"],
          feature_sha256=key,optimizer_updates=TOTAL*len(ARMS),repeated_updates=len(ARMS)*len(REPLAYS),
          recovery_sha256=sha(state),replays=replays,logical_state=seal(prev),
          ema={k:checkpoint.state_sha256(v) for k,v in prev["ema"].items()})
    if len(set(endpoint["ema"].values()))!=len(ARMS):
        raise ArithmeticError("Fitted weights coincide")
    save(out/"endpoint.json",endpoint)
    print("Saved matched attention and recurrent weights",sha(out/"endpoint.json"),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("fit","score"))
    parser.add_argument("--plan",type=Path,required=True)
    parser.add_argument("--sha256",required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    p,h,out = read(args.plan),args.sha256,args.output
    require_cuda(p)
    if sha(args.plan)!=h or out.resolve()!=args.plan.resolve().parent/"records":
        raise ValueError("Use the registered plan and allocated records directory")
    rhythm_frozen.configure_gpu(p)
    validate(p)
    with record_lock(out/"run.lock"):
        peers = core.data.load_peers(p)
        if args.stage=="fit":
            fit(p,h,out,peers)
        else:
            from . import recurrent_screen_evaluation
            recurrent_screen_evaluation.score(p,h,out,peers)
        core.data.verify_parents(peers)
        require_cuda(p)


if __name__=="__main__":
    main()
