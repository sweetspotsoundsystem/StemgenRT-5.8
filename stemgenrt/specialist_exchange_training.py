"""CUDA-only matched updates with atomic recovery and exact repeated transitions."""
import argparse
import copy
import hashlib
import math
from dataclasses import dataclass
from collections.abc import Callable
from pathlib import Path

import torch

from . import checkpoint, rhythm_frozen
from . import specialist_exchange as link, specialist_exchange_data as data
from . import specialist_exchange_objective as loss
from .peer_readout_training import read, record_lock, save, sha

ARMS, DEV = link.ARMS, data.DEVICE
TOTAL, INTERVAL = loss.STEPS, 20
TEST_STEPS = (2,561)
EMA_DECAY = .98
CONFIG = dict(schema=link.SCHEMA, seed=2026121401, score_device="cuda", fit_device="cuda",
              batch_size=2, optimizer_updates=TOTAL*len(ARMS), updates_per_arm=TOTAL,
              repeated_updates=len(TEST_STEPS)*len(ARMS), analytic_fits=0, arms=list(ARMS),
              primary="current", control="local", models_frozen=True, reset_after_seek=True)
TRAINING = dict(epochs=8, pairs_per_batch=2, peak_lr=loss.PEAK, final_lr=loss.END, ramp=loss.RAMP,
                optimizer="AdamW", betas=[.9,.99], weight_decay=.001, epsilon=1.e-8, clip_norm=.5,
                ema_decay=EMA_DECAY, endpoint="final_ema", save_interval=INTERVAL,
                replay=list(TEST_STEPS), spectral_fraction=loss.SPECTRAL_FRACTION,
                natural_weight=loss.NATURAL_WEIGHT, relative_floor=loss.FLOOR, fft=loss.FFT_SIZE,
                mixture_examples=280, physical_examples=560, artists=70, songs=97,
                geometry=[link.specification(k) for k in ARMS])
require_cuda = data.require_cuda


def validate(p):
    if (any(p.get(k)!=v or type(p[k]) is not type(v) for k,v in CONFIG.items())
            or p["training"]!=TRAINING or p.get("identity_check_only")
            or not p.get("stop_files") or not p["input_bindings"] or not p["source_bindings"]):
        raise ValueError("Unexpected fitting configuration")
    data.validate(p)


def binding(p,path,digest):
    if p!=read(path) or sha(path)!=digest:
        raise ValueError("The active GPU plan changed")
    validate(p)
    for k,v in (p["source_bindings"]|p["input_bindings"]).items():
        if sha(k)!=v:
            raise ValueError("Source or input changed: "+str(k))


def seal(value):
    """Hash parameters, Adam moments, step counters, all random states and example history."""
    h = hashlib.sha256()
    def visit(v):
        h.update(type(v).__name__.encode()+b"\0")
        if isinstance(v,torch.Tensor):
            h.update(repr((v.dtype,tuple(v.shape))).encode())
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(v,dict):
            for k in sorted(v):
                visit(k)
                visit(v[k])
        elif isinstance(v,(list,tuple)):
            for child in v:
                visit(child)
        elif v is None or type(v) in (str,float,int,bool):
            if type(v) is float and not math.isfinite(v):
                raise ValueError("Nonfinite history")
            h.update(repr(v).encode())
        else:
            raise TypeError(type(v))
        h.update(b"\xff")
    visit(value)
    return h.hexdigest()


@dataclass(frozen=True)
class SupervisedPrediction:
    """Optional training-only features accompany an otherwise ordinary prediction."""
    waveform: torch.Tensor
    messages: torch.Tensor


@dataclass(frozen=True)
class AdapterRecipe:
    """The CUDA optimizer and replay rules are shared across streaming readouts."""
    schema: str
    arms: tuple
    make: Callable
    inspect: Callable
    predict: Callable
    steps: int
    peak: float
    rate: Callable
    replays: tuple
    targets: Callable = loss.targets
    objective: Callable | None = None


def _predict_train(peers,rows,adapter=None):
    return data.predict(peers,rows,adapter,batched_grad=True)


DEFAULT = AdapterRecipe(link.SCHEMA,ARMS,link.Exchange,link.inspect_adapter,_predict_train,
                        TOTAL,loss.PEAK,loss.learning_rate,TEST_STEPS)


def new(p,*,recipe=DEFAULT):
    require_cuda(p)
    # All initialization is shared. Routing affects computation only.
    models,ema,opts = {},{},{}
    initial = None
    for k in recipe.arms:
        model = recipe.make(k).to(DEV)
        if initial is None:
            initial = copy.deepcopy(model.state_dict())
        model.load_state_dict(initial,strict=True)
        models[k] = model
        ema[k] = copy.deepcopy(model).eval().requires_grad_(False)
        opts[k] = torch.optim.AdamW(model.parameters(),lr=recipe.peak,betas=tuple(TRAINING["betas"]),
                    weight_decay=TRAINING["weight_decay"],eps=TRAINING["epsilon"],foreach=False,capturable=True)
    if len({checkpoint.state_sha256(m.state_dict()) for m in models.values()})!=1:
        raise ArithmeticError("Matched initializations changed")
    return models,ema,opts


def ensure_optimizer(opt,model,step,*,recipe=DEFAULT):
    params = list(model.parameters())
    if (type(opt) is not torch.optim.AdamW or len(opt.param_groups)!=1
            or set(opt.state)!=(set(params) if step else set())
            or [id(x) for x in params]!=[id(t) for t in opt.param_groups[0]["params"]]):
        raise ValueError("Optimizer ownership changed")
    group = opt.param_groups[0]
    if (not group["capturable"] or group["foreach"] is not False
            or group["betas"]!=tuple(TRAINING["betas"]) or group["eps"]!=TRAINING["epsilon"]
            or group["weight_decay"]!=TRAINING["weight_decay"]
            or group["lr"]!=(recipe.rate(step) if step else recipe.peak)):
        raise ValueError("The CUDA optimizer settings changed")
    for param,entry in opt.state.items():
        if (param.device!=DEV or set(entry)!={"step","exp_avg","exp_avg_sq"}
                or entry["step"].device!=DEV or float(entry["step"])!=step):
            raise ValueError("Invalid CUDA optimizer step")
        for key in ("exp_avg","exp_avg_sq"):
            t = entry[key]
            if (t.device!=DEV or t.shape!=param.shape or t.dtype!=torch.float32 or not torch.isfinite(t).all()
                    or (key=="exp_avg_sq" and (t<0.).any())):
                raise ValueError("Invalid CUDA Adam state")


def bundle(p,h,cache,systems,log,tests,*,recipe=DEFAULT):
    require_cuda(p)
    students,ema,opts = systems
    step = len(log)
    for arm in recipe.arms:
        ensure_optimizer(opts[arm],students[arm],step,recipe=recipe)
        recipe.inspect(students[arm],arm)
        recipe.inspect(ema[arm],arm)
    state = dict(schema=recipe.schema,plan_sha256=h,parents=data.RELEASE,cache=cache,
                 runtime=p["training_runtime"],backend=checkpoint._backend_state(),rng=checkpoint._rng_state(),
                 step=step,history=log,replays=tests,student={k:m.state_dict() for k,m in students.items()},
                 ema={k:m.state_dict() for k,m in ema.items()},adam={k:o.state_dict() for k,o in opts.items()})
    state = checkpoint._cpu_tree(state)
    return dict(contents=state,sha256=seal(state))


def checked(file,digest,h,*,recipe=DEFAULT):
    if not file.is_file() or file.is_symlink() or sha(file)!=digest:
        raise ValueError("Expected a matching checkpoint file")
    saved = torch.load(file,weights_only=True,map_location="cpu")
    state = saved["contents"]
    if (set(saved)!={"contents","sha256"} or seal(state)!=saved["sha256"]
            or state["schema"]!=recipe.schema or state["plan_sha256"]!=h or state["parents"]!=data.RELEASE
            or type(state["step"]) is not int or not 0<=state["step"]<=recipe.steps
            or len(state["history"])!=state["step"] or any(tuple(state[k])!=recipe.arms for k in ("ema","student","adam"))):
        raise ValueError("The snapshot is incomplete or belongs to a different study")
    return state


def restore(p,file,digest,h,cache,*,recipe=DEFAULT):
    require_cuda(p)
    state = checked(file,digest,h,recipe=recipe)
    if (state["cache"]!=cache or state["runtime"]!=p["training_runtime"]
            or state["backend"]!=checkpoint._backend_state()
            or [x["batch"] for x in state["history"]]!=p["order"][:state["step"]]
            or [x["step"] for x in state["replays"]]!=[i for i in recipe.replays if i<=state["step"]]):
        raise ValueError("Recovery inputs, environment or cursor changed")
    systems = new(p,recipe=recipe)
    students,ema,optimizers = systems
    for k in recipe.arms:
        students[k].load_state_dict(state["student"][k],strict=True)
        ema[k].load_state_dict(state["ema"][k],strict=True)
        optimizers[k].load_state_dict(state["adam"][k])
        ensure_optimizer(optimizers[k],students[k],state["step"],recipe=recipe)
    checkpoint._restore_rng(state["rng"],state["backend"])
    rebuilt = bundle(p,h,cache,systems,state["history"],state["replays"],recipe=recipe)
    if rebuilt["sha256"]!=seal(state):
        raise ArithmeticError("Restored state differs from the saved transition")
    return systems,state["history"],state["replays"]


def update(p,peers,cache,systems,step,*,recipe=DEFAULT):
    require_cuda(p)
    indices = p["order"][step-1]
    if len(indices)!=2 or len({p["schedule"][i]["artist"] for i in indices})!=2:
        raise ValueError("Expected two distinct training artists")
    rows = tuple(torch.cat(v,0) for v in zip(*(cache[i] for i in indices),strict=True))
    if any(x.device!=DEV or x.requires_grad or x.is_inference() for x in rows):
        raise RuntimeError("Every training tensor must be on the authorized GPU")
    with torch.no_grad():
        parent = recipe.predict(peers,rows)
        prepared = recipe.targets(parent,rows[-1],rows[-2])
    students,ema,opts = systems
    learning_rate = recipe.rate(step)
    summary = {}
    for arm in recipe.arms:
        require_cuda(p)
        model,opt = students[arm],opts[arm]
        if any(param.device!=DEV for param in model.parameters()):
            raise RuntimeError("Optimizer storage left CUDA")
        opt.param_groups[0]["lr"] = learning_rate
        opt.zero_grad(set_to_none=True)
        y = recipe.predict(peers,rows,model)
        waveform = y.waveform if isinstance(y,SupervisedPrediction) else y
        if step==1 and not torch.equal(waveform,parent):
            raise ArithmeticError("Zero residual changed the released training baseline")
        if recipe.objective is None:
            value,natural,guard = loss.objective(y,prepared)
        else:
            value,natural,guard = recipe.objective(y,prepared,arm)
        if not torch.isfinite(value):
            raise ArithmeticError("Nonfinite loss")
        value.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),TRAINING["clip_norm"],
                                             error_if_nonfinite=True,foreach=False)
        if (not norm>0 or any(t.grad is None or t.grad.device!=DEV for t in model.parameters())
                or any(t.grad is not None for m in peers.values() for t in m.parameters())):
            raise ArithmeticError("Invalid gradients or modified specialist")
        require_cuda(p)
        opt.step()
        with torch.no_grad():
            for active,average in zip(model.parameters(),ema[arm].parameters(),strict=True):
                average.lerp_(active,1.-EMA_DECAY)
        summary[arm] = [float(t.detach()) for t in (value,natural,guard,norm)]
    return dict(step=step,batch=indices,lr=learning_rate,values=summary)


def fit(p,h,out,peers):
    require_cuda(p)
    cache,info,signature = data.prepare(p,peers)
    state = out/"recovery.pt"
    record = out/"features.json"
    receipt = dict(plan_sha256=h,sha256=signature,artists=70,examples=560,device="cuda:0",clips=info)
    if record.exists():
        if read(record)!=receipt:
            raise ValueError("A regenerated cache differs from its registered values")
    else:
        save(record,receipt)
    if state.exists():
        systems,history,replays = restore(p,state,sha(state),h,signature)
    else:
        systems,history,replays = new(p),[],[]
    print("Matched training",len(history),TOTAL,signature,flush=True)
    for step in range(len(history)+1,TOTAL+1):
        require_cuda(p)
        row = update(p,peers,cache,systems,step)
        history.append(row)
        if step in TEST_STEPS:
            saved = out/f"before-{step}.pt"
            test,trace,test_proofs = restore(p,saved,sha(saved),h,signature)
            test_row = update(p,peers,cache,test,step)
            trace.append(test_row)
            a = bundle(p,h,signature,systems,history,replays)
            b = bundle(p,h,signature,test,trace,test_proofs)
            if b["sha256"]!=a["sha256"] or test_row!=row:
                raise ArithmeticError("Replaying an optimizer step changed the result")
            replays.append(dict(step=step,checkpoint=sha(saved),after=a["sha256"]))
            del test,a,b,trace
        if step%INTERVAL==0 or step+1 in TEST_STEPS or step in TEST_STEPS or step==TOTAL:
            require_cuda(p)
            data.verify_parents(peers)
            doc = bundle(p,h,signature,systems,history,replays)
            if step+1 in TEST_STEPS:
                checkpoint._atomic_save(out/f"before-{step+1}.pt",doc)
            checkpoint._atomic_save(state,doc)
            print("Completed",step,[(k,round(z[0],6)) for k,z in row["values"].items()],
                  "peak",torch.cuda.max_memory_allocated(),flush=True)
    require_cuda(p)
    previous = checked(state,sha(state),h)
    if (previous["step"]!=TOTAL or len(replays)!=len(TEST_STEPS)
            or any(previous["history"][i]["step"]!=i+1 for i in range(TOTAL))):
        raise ArithmeticError("Incomplete paired training")
    endpoint = dict(plan_sha256=h,parents=data.RELEASE,device="cuda:0",gpu_uuid=p["gpu_uuid"],
            feature_sha256=signature,optimizer_updates=TOTAL*len(ARMS),repeated_updates=len(ARMS)*len(TEST_STEPS),
            recovery_sha256=sha(state),replays=replays,logical_state=seal(previous),
            ema={k:checkpoint.state_sha256(v) for k,v in previous["ema"].items()})
    if len(set(endpoint["ema"].values()))!=len(ARMS):
        raise ArithmeticError("The three fitted models collapsed to identical weights")
    save(out/"endpoint.json",endpoint)
    print("Saved final CUDA adapters",sha(out/"endpoint.json"),flush=True)


def load_adapters(out,h,device,*,recipe=DEFAULT):
    endpoint = read(out/"endpoint.json")
    state = checked(out/"recovery.pt",endpoint["recovery_sha256"],h,recipe=recipe)
    if (state["step"]!=recipe.steps or endpoint["plan_sha256"]!=h or endpoint["logical_state"]!=seal(state)
            or endpoint["parents"]!=data.RELEASE or endpoint["feature_sha256"]!=state["cache"]
            or endpoint["replays"]!=state["replays"] or [v["step"] for v in state["replays"]]!=list(recipe.replays)):
        raise ValueError("Only the final EMA is eligible")
    result = {}
    for name in recipe.arms:
        a = recipe.make(name)
        a.load_state_dict(state["ema"][name],strict=True)
        recipe.inspect(a,name)
        if checkpoint.state_sha256(a.state_dict())!=endpoint["ema"][name]:
            raise ValueError("Saved adapter state differs")
        result[name] = a.eval().requires_grad_(False).to(device)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("fit","score"))
    parser.add_argument("--plan",required=True,type=Path)
    parser.add_argument("--sha256",required=True)
    parser.add_argument("--output",required=True,type=Path)
    args = parser.parse_args()
    p = read(args.plan)
    h = args.sha256
    require_cuda(p)
    rhythm_frozen.configure_gpu(p)
    binding(p,args.plan,h)
    if args.output.resolve()!=args.plan.resolve().parent/"records":
        raise ValueError("Use the allocated records directory")
    with record_lock(args.output/"run.lock"):
        peers = data.load_peers(p)
        if args.stage=="fit":
            if (args.output/"endpoint.json").exists():
                raise ValueError("The final adapter is already sealed")
            fit(p,h,args.output,peers)
        else:
            from . import specialist_exchange_evaluation as evaluation
            evaluation.score(p,h,args.output,peers,load_adapters(args.output,h,DEV))
        data.verify_parents(peers)
        require_cuda(p)


if __name__=="__main__":
    main()
