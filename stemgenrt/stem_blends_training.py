"""Scale complete-worker CUDA training to all sixteen paired music pages."""
import argparse
from functools import partial
import math
from pathlib import Path
from types import SimpleNamespace

import torch

from . import checkpoint, recurrent_screen as core, recurrent_screen_training as prior
from . import stem_response as earlier, stem_response_training as paired
from . import latent_exchange_training as exchange
from . import stem_blends as task, stem_blends_data as data, stem_blends_focus as focus
from . import stem_blends_objective as loss, stem_blends_trajectory as monitor
from .peer_readout_training import read,record_lock,save,sha

ARMS,DEV,TOTAL=task.ARMS,prior.DEV,task.STEPS
BATCHES=data.visits.BATCHES
REPLAYS=(2,141,1121,2101)
INTERVAL=20
RAMP=80
LIVE=prior.LIVE
RECIPE=SimpleNamespace(arms=ARMS,steps=TOTAL,schema=task.SCHEMA)
RULE={k:v for k,v in paired.RULE.items() if k!="minimum_recurrent_gain_db"}
RULE.update(control="shared",minimum_response_gain_db=0.,minimum_exchange_gain_db=0.)
CONFIG=paired.CONFIG|dict(schema=task.SCHEMA,arms=list(ARMS),primary="separate",control="shared",
                 updates_per_arm=TOTAL,optimizer_updates=len(ARMS)*TOTAL,
                 repeated_updates=len(ARMS)*len(REPLAYS))


def geometry(arm):
    if arm not in ARMS:
        raise ValueError("Unknown training remix")
    return earlier.geometry("response")|dict(arm=arm)


TRAINING={k:v for k,v in paired.TRAINING.items() if k not in
          ("page","attenuation","activity_floor","dry_weight","extra_weight","edits_per_stem","direction")}
TRAINING.update(updates=TOTAL,songs=175,ordinary_excerpts=4480,paired_examples=4480,
      input_examples=15680,primary_examples=8960,perturbed_examples=4480,geometry=[geometry(k) for k in ARMS],
      replay=list(REPLAYS),save_interval=INTERVAL,ramp=RAMP,ema=.99,pages=16,updates_per_page=BATCHES,
      distinct_excerpts=3960,distinct_artist_pairs=1467,appearances_per_artist=64,
      objective="moving-fader-plus-paired-orthogonal-blends",angles_degrees=list(task.ANGLES),
      consistency=loss.CONSISTENCY,blend_weight=loss.WEIGHT,power_floor=loss.FLOOR,
      exposure_examples=2240,exposure_weight=focus.WEIGHT,background_levels=list(focus.LEVELS),
      exposure_floor=focus.FLOOR,exposures_per_stem_and_level=280,
      preview_steps=list(monitor.MARKS),preview_artists=32,select_on_preview=False)
seal,require_cuda=prior.seal,prior.require_cuda


def rate(step,key):
    if type(step) is not int or not 1<=step<=TOTAL or key not in ("head","workers"):
        raise ValueError("Unknown group or step for the full schedule")
    peak=TRAINING["head_peak" if key=="head" else "worker_peak"]
    if step<=RAMP:
        return peak*(step/RAMP)
    phase=math.pi*(step-RAMP)/(TOTAL-RAMP)
    return peak*(.1+.45*(1.+math.cos(phase)))


def settings(p):
    expected = CONFIG|dict(training=TRAINING,objective=RULE,live_contract=LIVE)
    if (not isinstance(p,dict) or any(p.get(k)!=v for k,v in expected.items())
            or seal({k:p[k] for k in expected})!=seal(expected)
            or p.get("identity_check_only") or not p.get("stop_files") or not p.get("source_bindings")
            or not p.get("input_bindings") or set(p.get("seeds",{}))!=set(core.SEEDS)):
        raise ValueError("Expected the full blend study")


def exchange_parent(p):
    pin=p["exchange_source"]
    path=Path(pin["path"])
    folder=path.parent/"records"
    if set(pin)!={"path","sha256"} or pin["sha256"]!=sha(path):
        raise ValueError("Unexpected preceding study")
    for key in (path,folder/"endpoint.json",folder/"recovery.pt"):
        if p["input_bindings"].get(str(key))!=sha(key):
            raise ValueError("Changed exchange checkpoint")
    previous=read(path)
    exchange.settings(previous)
    return previous,folder,pin["sha256"]


def validate(p):
    settings(p)
    previous,_,_=exchange_parent(p)
    same=("models","fit_songs","manifest","held","pairs","excluded","forbidden_artists",
          "authorization","training_runtime","gpu_uuid","warmup_samples","scored_samples",
          "visit_source","transfer_source","frozen_result","seeds","recurrent_source","response_source")
    if (any(p[k]!=previous[k] for k in same) or any(p["input_bindings"].get(k)!=v
            for k,v in previous["input_bindings"].items())):
        raise ValueError("Changed music, start or runtime")
    data.assignments(p)
    monitor.slots(p)
    for key in ("source_bindings","input_bindings"):
        for name,digest in p[key].items():
            if sha(name)!=digest:
                raise ValueError("A bound input or source changed")


class BlendTrial(paired.WorkerTrial):
    total,replays=TOTAL,REPLAYS

    def training_arm(self, arm):
        return arm

    def input_views(self, audio, step):
        """A trial may append auxiliary views after the seven shared inputs."""
        return audio

    def labelled_views(self, audio, target, step):
        """Let a training variant prepare optional views from fixed labels."""
        return self.input_views(audio, step)

    def augment(self, value, outputs, ordinary, blended, step):
        """Preserve the original objective unless the trial specifies another term."""
        return value, []

    def optimize(self,group,opt,ema,peers,guard,step,value,y,ordinary,blended,terms):
        """Compute the trial objective and advance the current model once."""
        value,details=self.augment(value,y,ordinary,blended,step)
        return value,self.advance(group,opt,value,ema,peers,guard),details

    def prepare_page(self, p, h, out, peers, page):
        return data.prepare(p, h, out, peers, page)

    def update(self,p,peers,cache,systems,step):
        require_cuda(p)
        if type(step) is not int or not 1<=step<=TOTAL:
            raise ValueError("Invalid optimizer step")
        indices=p["order"][step-1]
        x,t=(torch.cat(items) for items in zip(*(cache[i] for i in indices),strict=True))
        if (x.shape!=(4,2,core.WARM+core.N) or t.shape!=(4,4,2,core.WARM+core.N)
                or any(v.device!=DEV or v.requires_grad or v.is_inference() for v in (x,t))):
            raise RuntimeError("Complete CUDA training pairs required")
        guard=partial(require_cuda,p)
        target,dry=(v[...,core.WARM:] for v in (t,x))
        with torch.no_grad():
            fixed=core.context(peers,x,core.WARM,guard)
            prepared=prior.base.targets(core.refine(fixed,None,"release"),target,dry)
            del fixed
            exposed,labels,which=focus.example(x[::2],t[::2],step,core.WARM)
            role,level=focus.assignment(step)
        students,ema,opts=systems
        first,values=None,{}
        for arm in self.recipe.arms:
            guard()
            group,opt=students[arm],opts[arm]
            if any(v.device!=DEV or not v.requires_grad for v in group.parameters()):
                raise RuntimeError("Require CUDA trainable workers")
            for key,g in zip(group.keys(),opt.param_groups,strict=True):
                g["lr"]=rate(step,key)
            opt.zero_grad(set_to_none=True)
            view=self.training_arm(arm)
            stereo,truth=task.blend(x[::2],t[::2],step,view)
            audio=self.labelled_views(torch.cat((x,stereo,exposed)),t[::2],step)
            rows=self.features(group,audio,guard)
            del audio
            y=core.refine(rows,group["head"],"joint")
            if step==1:
                unchanged=torch.cat((y[:4],y[6:7])).detach()
                if first is None:
                    first=unchanged
                elif not torch.equal(first,unchanged):
                    raise ArithmeticError("Initial estimates on unmodified inputs differ")
            normal,natural,control=prior.base.objective(y[:4],prepared,"joint")
            direct,equivariance=loss.terms(y[:4:2],y[4:6],target[::2],truth[...,core.WARM:],dry[::2],step,view)
            extra=(1.-loss.CONSISTENCY)*direct+loss.CONSISTENCY*equivariance
            protection=focus.objective(y[6:7],labels[...,core.WARM:],role)
            value=normal+loss.WEIGHT*extra+focus.WEIGHT*protection
            value,norms,details=self.optimize(group,opt,ema[arm],peers,guard,step,value,y,
                target[::2],truth[...,core.WARM:],(natural,control,direct,equivariance,protection))
            stats=(value,natural,control,direct,equivariance,protection)
            values[arm]=[float(v.detach()) for v in stats]+norms+details
            del rows,stats,y,value,normal,natural,control,direct,equivariance,extra,protection
        return dict(step=step,batch=indices,lr=[rate(step,k) for k in self.groups],values=values,
                    exposure=(role,level,int(which.item())),page=(step-1)//BATCHES,
                    codes={k:task.assignment(step,self.training_arm(k)) for k in self.recipe.arms})

    def fit(self,p,h,out,peers,*,trajectory=monitor):
        require_cuda(p)
        methods=("release","start",*self.recipe.arms)
        state=out/"recovery.pt"
        if (out/"endpoint.json").exists():
            raise ValueError("This training endpoint is complete")
        if state.exists():
            digest=sha(state)
            previous=self.checked(state,digest,h)
            cursor=previous["step"]
            pins=data.inventory(p,h,out,cursor)
            if previous["cache"]!=pins:
                raise ValueError("Cache fingerprint mismatch during recovery")
            logical=seal(previous)
            del previous
            systems,history,replays=self.restore(p,peers,state,digest,h,pins)
            trajectory.verify(p,h,out,cursor-1,methods=methods)
            if cursor in trajectory.MARKS:
                trajectory.measure(p,h,out,peers,systems[1],cursor,logical,methods=methods)
        else:
            systems,history,replays=self.new(p,peers),[],[]
            pins=[]
        cache,page=None,None
        for step in range(len(history)+1,TOTAL+1):
            require_cuda(p)
            index=(step-1)//BATCHES
            if page!=index:
                del cache
                cache,pin=self.prepare_page(p,h,out,peers,index)
                if len(pins)==index:
                    pins.append(pin)
                elif len(pins)!=index+1 or pins[index]!=pin:
                    raise ArithmeticError("Wrong page cursor or audio changed")
                page=index
            row=self.update(p,peers,cache,systems,step)
            history.append(row)
            if step in REPLAYS:
                # The prior recovery image can end on the preceding page.
                # Its restoration must bind exactly the pages consumed so far.
                before=sha(state)
                earlier_pins=data.inventory(p,h,out,step-1)
                test,trace,earlier=self.restore(p,peers,state,before,h,earlier_pins)
                if len(trace)!=step-1 or earlier!=replays:
                    raise ArithmeticError("Changed replay history")
                repeat=self.update(p,peers,cache,test,step)
                trace.append(repeat)
                a=self.bundle(p,h,pins,systems,history,replays)
                b=self.bundle(p,h,pins,test,trace,earlier)
                if repeat!=row or a["sha256"]!=b["sha256"] or sha(state)!=before:
                    raise ArithmeticError("Independent CUDA replay disagreed with the live step")
                replays.append(dict(step=step,checkpoint=before,after=a["sha256"],repeat=b["sha256"]))
                del test,a,b,trace
            if should_save(step):
                require_cuda(p)
                core.data.verify_parents(peers)
                snapshot=self.bundle(p,h,pins,systems,history,replays)
                checkpoint._atomic_save(state,snapshot)
                logical=snapshot["sha256"]
                del snapshot
                print("Completed",step,[(k,round(v[0],6)) for k,v in row["values"].items()],
                      "peak",torch.cuda.max_memory_allocated(),flush=True)
                if step in trajectory.MARKS:
                    trajectory.measure(p,h,out,peers,systems[1],step,logical,methods=methods)
        require_cuda(p)
        previous=self.checked(state,sha(state),h)
        if (previous["step"]!=TOTAL or [r["step"] for r in replays]!=list(REPLAYS)
                or previous["replays"]!=replays or previous["cache"]!=pins
                or data.inventory(p,h,out,TOTAL)!=pins or [x["batch"] for x in previous["history"]]!=p["order"]):
            raise ArithmeticError("Incomplete complementary blend study")
        logical=seal(previous)
        trajectory_pins=trajectory.verify(p,h,out,TOTAL,logical,methods=methods)
        endpoint=dict(plan_sha256=h,parents=core.data.RELEASE,device="cuda:0",gpu_uuid=p["gpu_uuid"],
              feature_sha256=pins,optimizer_updates=TOTAL*len(self.recipe.arms),repeated_updates=len(self.recipe.arms)*len(REPLAYS),
              recovery_sha256=sha(state),replays=replays,logical_state=logical,trajectory=trajectory_pins,
              ema={k:checkpoint.state_sha256(v) for k,v in previous["ema"].items()})
        if len(set(endpoint["ema"].values()))!=len(self.recipe.arms):
            raise ArithmeticError("Fitted weights coincide")
        require_cuda(p)
        save(out/"endpoint.json",endpoint)
        print("Saved final complete worker sets",sha(out/"endpoint.json"),flush=True)


def should_save(step):
    if type(step) is not int or not 1<=step<=TOTAL:
        raise ValueError("Invalid training boundary")
    return (step%INTERVAL==0 or step+1 in REPLAYS or step in REPLAYS
            or step in monitor.MARKS or step%BATCHES==0 or step==TOTAL)


trial=BlendTrial(RECIPE,TRAINING,rate)
checked,fit,restore=trial.checked,trial.fit,trial.restore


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
            from . import stem_blends_evaluation
            stem_blends_evaluation.score(p,h,out,peers)
        core.data.verify_parents(peers)
        require_cuda(p)


if __name__=="__main__":
    main()
