"""One CUDA-only paired comparison with fully trainable streaming workers."""
import argparse
from collections import Counter
import copy
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from . import checkpoint, recurrent_screen as core, recurrent_screen_training as prior
from . import stem_response as task
from .peer_readout_training import read, record_lock, save, sha

ARMS, DEV = task.ARMS,prior.DEV
TOTAL, INTERVAL, REPLAYS, PAGE = prior.TOTAL,prior.INTERVAL,prior.REPLAYS,prior.PAGE
DECAY, LIVE = prior.DECAY,prior.LIVE
RECIPE = SimpleNamespace(arms=ARMS,steps=TOTAL,schema=task.SCHEMA)
RULE = dict(minimum_gain_db=.20,minimum_matched_gain_db=.05,minimum_lower_db=0.,
            comparison="start",control="direct",minimum_recurrent_gain_db=0.,
            allowed_stem_loss_db=.05,maximum_transition_loss_db=.05,maximum_control_loss_db=.1,
            maximum_shortlist=1,screen_only=True,stretch_error_ratio=.01)
CONFIG = prior.CONFIG|dict(schema=task.SCHEMA,arms=list(ARMS),optimizer_updates=len(ARMS)*TOTAL,
              repeated_updates=len(ARMS)*len(REPLAYS),primary="response",control="direct")
TRAINING = {k:v for k,v in prior.TRAINING.items() if k not in ("geometry","objective","recurrent_peak","input_examples")}
TRAINING.update(input_examples=840,primary_examples=560,perturbed_examples=280,
                objective="joint-moving-fader-plus-attenuation",worker_peak=prior.CORE_RATE,
                geometry=[task.geometry(k) for k in ARMS],attenuation=task.LEVEL,
                activity_floor=task.FLOOR,dry_weight=task.SCALE,extra_weight=task.WEIGHT,
                source_order=list(task.SOURCES),direction="round-robin-opposite",edits_per_stem=70,
                trainable_workers="all",warmup_gradients=False)
require_cuda = prior.require_cuda
seal = prior.seal
checked = partial(prior.engine.checked,recipe=RECIPE)
prepare = prior.prepare


def rate(step,key):
    if key not in ("head","workers"):
        raise ValueError("Unexpected parameter group")
    return prior.rate(step,"head" if key=="head" else "recurrent")


def settings(p):
    expected = CONFIG|dict(training=TRAINING,objective=RULE,live_contract=LIVE)
    if (not isinstance(p,dict) or any(p.get(k)!=v for k,v in expected.items())
            or seal({k:p[k] for k in expected})!=seal(expected)
            or p.get("identity_check_only") or not p.get("stop_files") or not p.get("source_bindings")
            or not p.get("input_bindings") or set(p.get("seeds",{}))!=set(core.SEEDS)):
        raise ValueError("Expected the registered paired attenuation test")


def assignments(p):
    rows,order = p["schedule"],p["order"]
    if (len(rows)!=2*TOTAL or len(order)!=TOTAL
            or sorted(i for pair in order for i in pair)!=list(range(2*TOTAL))):
        raise ValueError("Changed training order")
    roles = []
    labels = {name+"_"+kind for name in task.SOURCES for kind in ("solo","absent")}
    for step,(i,j) in enumerate(order,1):
        if (rows[i]["view"] not in labels or rows[i]["artist"]==rows[j]["artist"] or rows[i]["donor"] is not None
                or rows[j]["donor"] is None or rows[j]["view"] not in ("fade","cut")):
            raise ValueError("The two base passages must come from different training artists")
        roles.append(task.route(step))
    if Counter(i for pair in roles for i in pair)!=Counter({j:70 for j in range(4)}):
        raise ValueError("Expected seventy attenuations per instrument")
    return roles


def recurrent_parent(p):
    pin = p["recurrent_source"]
    path = Path(pin["path"])
    if set(pin)!={"path","sha256"} or sha(path)!=pin["sha256"]:
        raise ValueError("Unverified recurrent control")
    records = path.parent/"records"
    for f in (path,records/"endpoint.json",records/"recovery.pt"):
        if p["input_bindings"].get(str(f))!=sha(f):
            raise ValueError("Changed recurrent reference")
    anchor = read(path)
    prior.settings(anchor)
    return anchor,records,pin["sha256"]


def validate(p):
    settings(p)
    anchor,_,_ = recurrent_parent(p)
    same = ("models","fit_songs","manifest","held","pairs","excluded","forbidden_artists",
            "authorization","training_runtime","gpu_uuid","warmup_samples","scored_samples",
            "visit_source","schedule","order","transfer_source","frozen_result","seeds")
    if (any(p[k]!=anchor[k] for k in same) or any(p["input_bindings"].get(k)!=v
            for k,v in anchor["input_bindings"].items())):
        raise ValueError("Changed data, seed or reference")
    assignments(p)
    for key in ("source_bindings","input_bindings"):
        for name,digest in p[key].items():
            if sha(name)!=digest:
                raise ValueError("Bound source or input changed: "+name)


class WorkerTrial:
    """One paired training loop, including exact restart, for both model families."""
    groups = ("head","workers")
    total,replays = TOTAL,REPLAYS

    def __init__(self,recipe,training,rate):
        if recipe.steps!=self.total or len(recipe.arms)!=2 or len(set(recipe.arms))!=2:
            raise ValueError("Expected one matched pair on the fixed schedule")
        self.recipe,self.training,self.rate = recipe,training,rate
        self.checked = partial(prior.engine.checked,recipe=recipe)

    def initialize(self,peers,seed,arm,students):
        return task.private(peers,seed)

    def inspect(self,group,arm):
        if tuple(group)!=self.groups:
            raise ValueError("Wrong optimizer or model groups")
        core.model.inspect_adapter(group["head"],"joint")

    def features(self,group,audio,guard):
        return core.context(group["workers"],audio,core.WARM,guard)

    def loss_arm(self,arm):
        return arm

    def new(self,p,peers):
        require_cuda(p)
        core.data.verify_parents(peers)
        seed = core.seed_head(p,"start",DEV)
        students,ema,opts = {},{},{}
        for arm in self.recipe.arms:
            require_cuda(p)
            group = self.initialize(peers,seed,arm,students).requires_grad_(True).train()
            if any(v.device!=DEV or not v.requires_grad or v.dtype!=torch.float32 for v in group.parameters()):
                raise ArithmeticError("All trainable parameters must be FP32 on the registered GPU")
            students[arm] = group
            ema[arm] = copy.deepcopy(group).eval().requires_grad_(False)
            groups = [dict(params=list(net.parameters()),lr=self.rate(1,k)) for k,net in group.items()]
            opts[arm] = torch.optim.AdamW(groups,betas=tuple(self.training["betas"]),eps=self.training["eps"],
                    weight_decay=self.training["weight_decay"],foreach=False,capturable=True)
        if len({seal(g.state_dict()) for g in students.values()})!=1:
            raise ArithmeticError("The two comparisons did not start together")
        return students,ema,opts

    def verify_opt(self,optimizer,group,step):
        params = list(group.parameters())
        if (type(optimizer) is not torch.optim.AdamW or len(optimizer.param_groups)!=len(group)
                or set(optimizer.state)!=(set(params) if step else set())
                or any(t.device!=DEV or not t.requires_grad for t in params)):
            raise ValueError("Optimizer does not own the intended GPU tensors")
        for (k,net),options in zip(group.items(),optimizer.param_groups,strict=True):
            if ([id(v) for v in options["params"]]!=[id(v) for v in net.parameters()]
                    or not options["capturable"] or options["foreach"] is not False
                    or options["betas"]!=tuple(self.training["betas"]) or options["eps"]!=self.training["eps"]
                    or options["weight_decay"]!=self.training["weight_decay"]
                    or options["lr"]!=self.rate(max(step,1),k)):
                raise ValueError("Optimizer settings or effective learning rates changed")
        for x,row in optimizer.state.items():
            if (set(row)!={"step","exp_avg","exp_avg_sq"} or row["step"].device!=DEV
                    or float(row["step"])!=step or any(v.dtype!=torch.float32 or v.device!=DEV
                    or v.shape!=x.shape or not torch.isfinite(v).all() for v in (row["exp_avg"],row["exp_avg_sq"]))
                    or (row["exp_avg_sq"]<0).any()):
                raise ArithmeticError("Invalid CUDA optimizer state")

    def bundle(self,p,h,key,systems,history,replays):
        require_cuda(p)
        students,ema,opts = systems
        for arm in self.recipe.arms:
            self.verify_opt(opts[arm],students[arm],len(history))
            for group in (students[arm],ema[arm]):
                self.inspect(group,arm)
                if (tuple(group["workers"])!=core.model.SOURCES
                        or any(v.device!=DEV or v.dtype!=torch.float32 or not torch.isfinite(v).all()
                               for v in group.parameters())):
                    raise ArithmeticError("Invalid worker parameters")
        state = dict(schema=self.recipe.schema,plan_sha256=h,parents=core.data.RELEASE,cache=key,
                     runtime=p["training_runtime"],backend=checkpoint._backend_state(),rng=checkpoint._rng_state(),
                     step=len(history),history=history,replays=replays,student={k:m.state_dict() for k,m in students.items()},
                     ema={k:m.state_dict() for k,m in ema.items()},adam={k:o.state_dict() for k,o in opts.items()})
        state = checkpoint._cpu_tree(state)
        return dict(contents=state,sha256=seal(state))

    def restore(self,p,peers,path,digest,h,key):
        require_cuda(p)
        state = self.checked(path,digest,h)
        if (state["cache"]!=key or state["runtime"]!=p["training_runtime"]
                or state["backend"]!=checkpoint._backend_state()
                or [x["batch"] for x in state["history"]]!=p["order"][:state["step"]]
                or [x["step"] for x in state["replays"]]!=[s for s in self.replays if s<=state["step"]]):
            raise ValueError("Recovery inputs, cursor or runtime changed")
        systems = self.new(p,peers)
        students,ema,opts = systems
        for k in self.recipe.arms:
            students[k].load_state_dict(state["student"][k],strict=True)
            ema[k].load_state_dict(state["ema"][k],strict=True)
            opts[k].load_state_dict(state["adam"][k])
            self.verify_opt(opts[k],students[k],state["step"])
        checkpoint._restore_rng(state["rng"],state["backend"])
        rebuilt = self.bundle(p,h,key,systems,state["history"],state["replays"])
        if rebuilt["sha256"]!=seal(state):
            raise ArithmeticError("Restoring the training state changed its contents")
        return systems,state["history"],state["replays"]

    def advance(self,group,opt,value,moving_average,peers,guard):
        require_training = all(v.device==DEV and v.requires_grad for v in group.parameters())
        if not require_training or value.device!=DEV:
            raise RuntimeError("Optimization must remain on CUDA")
        guard()
        if not torch.isfinite(value):
            raise ArithmeticError("Nonfinite worker objective")
        value.backward()
        return self.apply_gradients(group,opt,moving_average,peers,guard)

    def apply_gradients(self,group,opt,moving_average,peers,guard):
        """Clip the two registered CUDA groups, then update Adam and the moving average."""
        if any(v.device!=DEV or not v.requires_grad for v in group.parameters()):
            raise RuntimeError("Optimization must remain on CUDA")
        guard()
        norms = []
        for net in group.values():
            if any(t.grad is None or t.grad.device!=DEV for t in net.parameters()):
                raise RuntimeError("Disconnected worker or misplaced gradient")
            norm = nn.utils.clip_grad_norm_(net.parameters(),self.training["clip"],error_if_nonfinite=True,foreach=False)
            if not norm>0:raise ArithmeticError("Empty gradient group")
            norms.append(float(norm))
        if any(t.grad is not None for child in peers.values() for t in child.parameters()):
            raise ArithmeticError("Gradient reached a frozen comparison")
        guard()
        opt.step()
        with torch.no_grad():
            for moving,current in zip(moving_average.parameters(),group.parameters(),strict=True):
                moving.lerp_(current,1.-self.training["ema"])
        return norms

    def update(self,p,peers,cache,systems,step):
        require_cuda(p)
        if type(step) is not int or not 1<=step<=TOTAL:
            raise ValueError("Invalid update cursor")
        indices = p["order"][step-1]
        x,t = (torch.cat(items) for items in zip(*(cache[i] for i in indices),strict=True))
        if (x.shape!=(4,2,core.WARM+core.N) or t.shape!=(4,4,2,core.WARM+core.N)
                or any(v.device!=DEV or v.requires_grad or v.is_inference() for v in (x,t))):
            raise RuntimeError("Every physical example must be on the registered GPU")
        guard = partial(require_cuda,p)
        roles = task.route(step)
        audio,delta = task.paired(x,t,roles)
        target,dry,diff = (v[...,core.WARM:] for v in (t,x,delta))
        with torch.no_grad():
            fixed = core.context(peers,x,core.WARM,guard)
            prepared = prior.base.targets(core.refine(fixed,None,"release"),target,dry)
            del fixed
        students,ema,opts = systems
        first,values = None,{}
        for arm in self.recipe.arms:
            guard()
            group,opt = students[arm],opts[arm]
            if any(v.device!=DEV or not v.requires_grad for v in group.parameters()):
                raise RuntimeError("All updates require CUDA")
            for key,g in zip(group.keys(),opt.param_groups,strict=True):
                g["lr"] = self.rate(step,key)
            opt.zero_grad(set_to_none=True)
            rows = self.features(group,audio,guard)
            y = core.refine(rows,group["head"],"joint")
            if step==1:
                if first is None:first = y.detach()
                elif not torch.equal(first,y.detach()):raise ArithmeticError("Different starting predictions")
            normal,natural,control = prior.base.objective(y[:4],prepared,"joint")
            extra = task.additional(y,target,dry,diff,self.loss_arm(arm))
            value = normal+task.WEIGHT*extra
            norms = self.advance(group,opt,value,ema[arm],peers,guard)
            values[arm] = [float(v.detach()) for v in (value,natural,control,extra)]+norms
            del rows,y,value,normal,natural,control,extra
        return dict(step=step,batch=indices,roles=list(roles),lr=[self.rate(step,k) for k in self.groups],values=values)

    def fit(self,p,h,out,peers):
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
            systems,history,replays = self.restore(p,peers,state,sha(state),h,key)
        else:
            systems,history,replays = self.new(p,peers),[],[]
        for step in range(len(history)+1,TOTAL+1):
            require_cuda(p)
            row = self.update(p,peers,cache,systems,step)
            history.append(row)
            if step in REPLAYS:
                # The atomic recovery image is the complete state just before
                # this step. Keep it until both executions have agreed.
                before = sha(state)
                test,trace,earlier = self.restore(p,peers,state,before,h,key)
                if len(trace)!=step-1 or earlier!=replays:
                    raise ArithmeticError("Different cursor on the independent reload")
                test_row = self.update(p,peers,cache,test,step)
                trace.append(test_row)
                a = self.bundle(p,h,key,systems,history,replays)
                b = self.bundle(p,h,key,test,trace,earlier)
                if b["sha256"]!=a["sha256"] or test_row!=row:
                    raise ArithmeticError("Replayed GPU transition changed its result")
                if sha(state)!=before:
                    raise ArithmeticError("The recovery image changed during replay")
                replays.append(dict(step=step,checkpoint=before,after=a["sha256"],repeat=b["sha256"]))
                del test,a,b,trace
            if step%INTERVAL==0 or step+1 in REPLAYS or step in REPLAYS or step==TOTAL:
                require_cuda(p)
                core.data.verify_parents(peers)
                doc = self.bundle(p,h,key,systems,history,replays)
                checkpoint._atomic_save(state,doc)
                del doc
                print("Completed",step,[(k,round(v[0],6)) for k,v in row["values"].items()],
                      "peak",torch.cuda.max_memory_allocated(),flush=True)
        require_cuda(p)
        prev = self.checked(state,sha(state),h)
        if (prev["step"]!=TOTAL or [r["step"] for r in replays]!=list(REPLAYS)
                or prev["replays"]!=replays or prev["cache"]!=key
                or [x["batch"] for x in prev["history"]]!=p["order"]):
            raise ArithmeticError("Incomplete matched training")
        endpoint = dict(plan_sha256=h,parents=core.data.RELEASE,device="cuda:0",gpu_uuid=p["gpu_uuid"],
              feature_sha256=key,optimizer_updates=TOTAL*len(self.recipe.arms),repeated_updates=len(self.recipe.arms)*len(REPLAYS),
              recovery_sha256=sha(state),replays=replays,logical_state=seal(prev),
              ema={k:checkpoint.state_sha256(v) for k,v in prev["ema"].items()})
        if len(set(endpoint["ema"].values()))!=len(self.recipe.arms):
            raise ArithmeticError("Fitted weights coincide")
        save(out/"endpoint.json",endpoint)
        print("Saved both complete worker sets and their attention heads",sha(out/"endpoint.json"),flush=True)


trial = WorkerTrial(RECIPE,TRAINING,rate)
new,verify_opt,bundle = trial.new,trial.verify_opt,trial.bundle
restore,update,fit = trial.restore,trial.update,trial.fit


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
    prior.rhythm_frozen.configure_gpu(p)
    validate(p)
    with record_lock(out/"run.lock"):
        peers = core.data.load_peers(p)
        if args.stage=="fit":
            fit(p,h,out,peers)
        else:
            from . import stem_response_evaluation
            stem_response_evaluation.score(p,h,out,peers)
        core.data.verify_parents(peers)
        require_cuda(p)


if __name__=="__main__":
    main()
