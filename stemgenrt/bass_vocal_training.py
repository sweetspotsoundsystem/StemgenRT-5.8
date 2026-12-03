"""Counter-addressed paired training of Bass and Vocals with real optimizer restoration."""
import argparse
import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch import nn

from . import bass_mask_pilot as paired, bass_vocal_coupling as method, checkpoint
from .joint_residual_training import check_track, read_audio
from .joint_teacher_training import configure, runtime
from .mask_teacher_training import render
from .peer_readout_training import allowed, read, record_lock, save, sha
from .vocal_symmetry_training import systems

OPTIONS={"recipe":method.RECIPE,"parameters":method.head_parameters}
GUARDS=("bass_solo","bass_absent","vocals_solo","vocals_absent")


def make_schedule(items,seed):
    """Pair each physical crop with one distinct same-corpus vocal donor and balance all source guards."""
    def key(*fields):
        import json
        return hashlib.sha256(json.dumps([seed,*fields],separators=(",",":")).encode()).digest()
    groups={}
    for item in items:
        groups.setdefault(item["root"],[]).append(item)
    native=[];mixed=[]
    for root in sorted(groups):
        artists=sorted(groups[root],key=lambda r:key("artist",root,r["artist"]))
        counts={len(r["offsets"]) for r in artists}
        if len(artists)<2 or len({r["artist"] for r in artists})!=len(artists) or len(counts)!=1 or 0 in counts:
            raise ValueError("Require distinct artists with equally many excerpts in each corpus")
        for i,row in enumerate(artists):
            for k,offset in enumerate(sorted(row["offsets"])):
                step={"id":row["id"],"offset":offset}
                donor=artists[(i+1+(2*k)%(len(artists)-1))%len(artists)]
                source=sorted(donor["offsets"])[(k+1)%len(donor["offsets"])]
                native.append(dict(step,donor=None))
                mixed.append(dict(step,donor={"id":donor["id"],"offset":source}))
    for mode,rows in enumerate((native,mixed)):
        rows.sort(key=lambda a:key("order",mode,a["id"],a["offset"]))
        for i,row in enumerate(rows):row["guard"]=GUARDS[(i+2*mode)%len(GUARDS)]
    return [r for pair in zip(native,mixed,strict=True) for r in pair]


def validate(p,digest,plan):
    if (sha(plan)!=digest or p["schema"]!=method.RECIPE.schema or p["lr"]!=method.LR or p["steps"]!=method.STEPS
            or (p["warmup_samples"],p["scored_samples"])!=(88064,176512)
            or any(sha(f)!=h for f,h in (p["input_bindings"]|p["source_bindings"]).items())):
        raise ValueError("Changed Bass and Vocals protocol or scientific input")
    items=[r for name in ("fit","transfer","development") for r in p[name]]
    if len({r["artist"] for r in items})!=len(items):raise ValueError("Evaluation artists must be held outside fitting")
    fit={r["id"]:r for r in p["fit"]}
    addresses={(r["id"],offset) for r in fit.values() for offset in r["offsets"]}
    schedule=p["schedule"]
    nat=[];remixed=[];donors=[]
    for a in schedule:
        k=(a["id"],a["offset"])
        if a["guard"] not in GUARDS or k not in addresses:raise ValueError("Unknown training address")
        if a["donor"] is None:nat.append(k);continue
        donor=(a["donor"]["id"],a["donor"]["offset"])
        if (donor not in addresses or fit[a["id"]]["artist"]==fit[donor[0]]["artist"]
                or fit[a["id"]]["root"]!=fit[donor[0]]["root"]):
            raise ValueError("Invalid within-corpus vocal donor")
        remixed.append(k);donors.append(donor)
    if (schedule!=make_schedule(p["fit"],p["seed"]) or len(schedule)!=method.STEPS or any(len(v)!=len(addresses) or set(v)!=addresses for v in (nat,remixed,donors))
            or any(sum(r["guard"]==g for r in schedule)!=method.STEPS//4 for g in GUARDS)):
        raise ValueError("Unbalanced native and remixed training addresses")


def training_device(p):
    if p.get("fit_device") != "cuda" or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("Paired research training requires a CUDA plan and one available GPU")
    return "cuda"


def check_runtime(p, digest, out, *, create):
    device = training_device(p)
    identity = {"plan_sha256": digest, "runtime": runtime(device), "parents": p["peers"]}
    if identity["runtime"] != p["training_runtime"]:
        raise ValueError("CUDA training environment differs from the registered runtime")
    file = out/"fit-identity.json"
    if file.is_file():
        if read(file) != identity:
            raise ValueError("The saved training environment differs")
    elif create and not (out/"paired.pt").exists():
        save(file, identity)
    else:
        raise ValueError("Missing the checkpoint's CUDA training identity")


def parent_pair(models):
    return nn.ModuleDict({"bass":models[3],"vocals":models[4]}).eval().requires_grad_(False)


def materialize(p,models,items,address,seen):
    track=models[0][address["id"]];check_track(track,items[address["id"]])
    refs=read_audio(track,address["offset"],p,seen);donor=None
    if address["donor"] is not None:
        d=address["donor"];track=models[0][d["id"]];check_track(track,items[d["id"]])
        donor=read_audio(track,d["offset"],p,seen)["vocals"]
    mix,bass,vocals,other,gain=method.remix(refs["mixture"],refs["bass"],refs["vocals"],refs["other"],donor)
    audio,bt,vt=method.source_views(mix,bass,vocals,address["guard"])
    ot=torch.stack((other,.25*other))
    signature=hashlib.sha256()
    for x in (audio,bt,vt,ot):signature.update(x.contiguous().numpy().tobytes())
    return audio,bt,vt,ot,{"donor_gain":gain,"waveforms_and_targets_sha256":signature.hexdigest()}


def update(p,models,parents,students,opts,items,address,seen):
    warm=p["warmup_samples"]
    audio,bt,vt,ot,identity=materialize(p,models,items,address,seen)
    device = next(parents.parameters()).device
    if device.type != "cuda" or p.get("fit_device") != "cuda":
        raise ValueError("Bass and Vocals optimizer updates require CUDA model parameters")
    audio,bt,vt,ot=(tensor.to(device) for tensor in (audio,bt,vt,ot))
    with torch.no_grad():
        pb,pv=method.emit(parents,audio,warm)
        drums=render(models[2],audio[:2],warm)
    bt,vt,ot=bt[...,warm:],vt[...,warm:],ot[...,warm:]
    metrics={}
    for arm in method.RECIPE.arms:
        model,opt=students[arm],opts[arm]
        opt.zero_grad(set_to_none=True)
        b,v=method.emit(model,audio,warm)
        loss,cross=method.components(b,v,pb,pv,drums,audio[...,warm:],bt,vt,ot,arm)
        if not torch.isfinite(loss):raise ArithmeticError("Nonfinite Bass and Vocals loss")
        loss.backward()
        grad={}
        for stem in method.STEMS:
            head=model["bass"].base.backbone.mask_heads if stem=="bass" else model["vocals"].backbone.mask_heads
            grad[stem]=float(torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True))
        params = tuple(method.head_parameters(model).values())
        if loss.device != device or any(v.device != device or v.grad is None or v.grad.device != device for v in params):
            raise RuntimeError("An objective, trainable parameter or gradient left the registered GPU")
        opt.step()
        if any(v.device != device for state in opt.state.values() for v in state.values()):
            raise RuntimeError("Adam state left the registered GPU")
        metrics[arm]={"loss":float(loss.detach()),"cross_term_normalized":cross,"gradient_norms":grad}
    return {"address":address,"audio":identity,"arms":metrics,"training_device":str(device)}


def signatures(students,opts):
    result={}
    for arm in method.RECIPE.arms:
        params=method.head_parameters(students[arm])
        adam=opts[arm].state_dict()
        slots={f"{i}.{k}":v for i,z in adam["state"].items() for k,v in z.items()}
        result[arm]={"parameters":checkpoint.state_sha256({n:v.detach() for n,v in params.items()}),
            "adam":checkpoint.state_sha256(slots),"adam_slots":len(adam["state"])}
    return result


def first_checkpoint(path,dst):
    digest=sha(path)
    if dst.exists():
        if sha(dst)!=digest:raise ValueError("The first optimizer checkpoint changed")
        return
    with tempfile.NamedTemporaryFile(dir=dst.parent,delete=False) as stream:
        tmp=Path(stream.name)
        try:
            with path.open("rb") as src:
                import shutil
                shutil.copyfileobj(src,stream)
            stream.flush();os.fsync(stream.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True);raise
    try:
        if sha(tmp)!=digest:raise OSError("Incomplete first-step checkpoint copy")
        os.replace(tmp,dst)
    finally:tmp.unlink(missing_ok=True)


def fit(p,digest,out,models,stop_after):
    check_runtime(p,digest,out,create=True)
    parents=parent_pair(models);initial=checkpoint.state_sha256(parents.state_dict())
    students,opts=paired.new_students(parents,**OPTIONS,learning_rate=method.LR,capturable=True)
    path=out/"paired.pt";history=[];seen=set();items={r["id"]:r for r in p["fit"]}
    if path.exists():
        history=paired.restore_students(path,students,opts,plan_sha256=digest,target=method.RECIPE.targets[0],
            parents=p["peers"],base_state_sha256=initial,schedule=p["schedule"],**OPTIONS,learning_rate=method.LR,runtime_device="cuda")
        print("Restored both Adam optimizers at",len(history),flush=True)
        if len(history)==1:first_checkpoint(path,out/"step-one.pt")
        if len(history)==2:
            save(out/"step-two.json",{"plan_sha256":digest,"update":history[-1],"states":signatures(students,opts)})
    for step,address in enumerate(p["schedule"][len(history):],start=len(history)+1):
        if step>stop_after:break
        allowed(p)
        row=update(p,models,parents,students,opts,items,address,seen)
        if step==1:
            state=signatures(students,opts)
            if state["separate"]!=state["coupled"] or row["arms"]["separate"]!=row["arms"]["coupled"]:
                raise ValueError("The matched first residual gradients or Adam updates differ")
        history.append(row)
        if step<=2 or step%4==0 or step==stop_after:
            paired.save_step(path,students,opts,p["peers"],initial,digest,method.RECIPE.targets[0],p["steps"],history,**OPTIONS)
            if step==1:first_checkpoint(path,out/"step-one.pt")
            if step==2:save(out/"step-two.json",{"plan_sha256":digest,"update":row,"states":signatures(students,opts)})
        print("Paired update",step,address["guard"],flush=True)
    if len(history)!=p["steps"]:return
    h=sha(path);arms={}
    for arm in method.RECIPE.arms:
        loaded=method.deploy(parents,p["peers"],path,h,arm)
        states={s:checkpoint.state_sha256(loaded[s].state_dict()) for s in method.STEMS}
        assert states=={s:checkpoint.state_sha256(students[arm][s].state_dict()) for s in method.STEMS}
        arms[arm]=states
    eq={"device":"cuda","runtime_sha256":sha(out/"fit-identity.json"),"plan_sha256":digest,"checkpoint_sha256":h,"step_one_sha256":sha(out/"step-one.pt"),"steps":len(history),
        "original_clips":sum(r["address"]["donor"] is None for r in history),"remixed_clips":sum(r["address"]["donor"] is not None for r in history),"arms":arms}
    if (out/"endpoint.json").exists() and read(out/"endpoint.json")!=eq:raise ValueError("Sealed Bass and Vocal states changed")
    save(out/"endpoint.json",eq)


def replay(p,digest,out,models):
    check_runtime(p,digest,out,create=False)
    parents=parent_pair(models);students,opts=paired.new_students(parents,**OPTIONS,learning_rate=method.LR,capturable=True)
    first=out/"step-one.pt";sealed=read(out/"endpoint.json")
    if sha(first)!=sealed["step_one_sha256"]:raise ValueError("Changed first optimizer checkpoint")
    history=paired.restore_students(first,students,opts,plan_sha256=digest,target=method.RECIPE.targets[0],
        parents=p["peers"],base_state_sha256=checkpoint.state_sha256(parents.state_dict()),schedule=p["schedule"],
        **OPTIONS,learning_rate=method.LR,runtime_device="cuda")
    if len(history)!=1:raise ValueError("A real first-update checkpoint is required for replay")
    rec=update(p,models,parents,students,opts,{r["id"]:r for r in p["fit"]},p["schedule"][1],set())
    second=read(out/"step-two.json")
    if (second["plan_sha256"]!=digest or rec!=second["update"] or signatures(students,opts)!=second["states"]):
        raise ValueError("Bass/Vocals waveforms, gradients, trained weights or Adam moments changed at restart")
    save(out/"recovery-verification.json",{"device":"cuda","plan_sha256":digest,"first_sha256":sha(first),"second_update_exact":True,
         "states":second["states"],"input_sha256":rec["audio"]["waveforms_and_targets_sha256"]})


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("stage",choices=("fit","replay","score","report"))
    ap.add_argument("--plan",type=Path,required=True);ap.add_argument("--sha256",required=True);ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--stop-after",type=int,default=method.STEPS);ap.add_argument("--panel",choices=("development","transfer"))
    ap.add_argument("--shard",nargs=2,type=int,default=(0,1));a=ap.parse_args();p=read(a.plan);validate(p,a.sha256,a.plan)
    if (a.stage=="score")!=(a.panel is not None) or not 0<=a.shard[0]<a.shard[1]:ap.error("Invalid panel or shard")
    if not 1<=a.stop_after<=method.STEPS or (a.stage!="fit" and a.stop_after!=method.STEPS) or a.stage!="score" and tuple(a.shard)!=(0,1):ap.error("Invalid stage options")
    allowed(p)
    device = training_device(p) if a.stage in ("fit","replay") else p.get("score_device","cpu")
    if device not in ("cuda","cpu"):ap.error("Unknown measurement device")
    configure(p["seed"],device);a.output.mkdir(exist_ok=True,parents=True)
    from . import bass_vocal_evaluation as evaluation
    if a.stage=="report":evaluation.report(p,a.sha256,a.output);return
    models=systems(p,device)
    if a.stage=="fit":
        with record_lock(a.output/"fit.lock"):fit(p,a.sha256,a.output,models,a.stop_after)
    elif a.stage=="replay":replay(p,a.sha256,a.output,models)
    else:evaluation.collect(p,a.sha256,a.output,models,a.panel,tuple(a.shard))
