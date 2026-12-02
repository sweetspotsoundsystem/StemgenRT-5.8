"""Train and recover matched vocal readouts with native or four-view frozen supervision."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import bass_mask_pilot as paired, checkpoint, vocal_symmetry as method
from .bass_agreement import load_gate
from .bass_coherence_training import load_streams
from .filtered_bass import FilteredBassSeparator
from .joint_residual_training import check_track, read_audio
from .joint_teacher_training import configure, runtime
from .mask_teacher_training import render
from .peer_readout_training import allowed,read,record_lock,save,sha


def systems(p, device):
    release, parent, tracks = load_streams(p,"cpu")
    ref=p["filter"]
    gate=load_gate(ref["path"],ref["sha256"],"conditional",p["child_state_sha256"])
    bass=FilteredBassSeparator(parent,gate).eval().requires_grad_(False)
    peers={k:checkpoint.state_sha256(m.state_dict()) for k,m in
           (("drums",release["drums"]),("bass",bass),("vocals",release["vocals"]))}
    if peers!=p["peers"]:
        raise ValueError("Frozen streaming peer states differ")
    return tracks,release["bass"].to(device),release["drums"].to(device),bass.to(device),release["vocals"].to(device)


def update(students, optimizers, parent, drums, bass, wave, warm, device):
    m,b,v,o=(wave[k].to(device) for k in ("mixture","bass","vocals","other"))
    audio=torch.stack((m,b+.25*(m-b),v,m-v))
    mix=audio[...,warm:]
    truth=torch.stack((v,o,.25*v,.25*o,v,torch.zeros_like(v)))[...,warm:]
    with torch.no_grad():
        ds=render(drums,audio[:2],warm)
        raw=bass.render(F.pad(audio[:2],(0,128)))
        if not torch.equal(raw.delayed_mixture[...,warm+128:],mix[:2]):
            raise ValueError("Lost filtered Bass delay and flush")
        fixed=ds+raw.deployed[:,0,:,warm+128:]
        targets=method.projected_views(parent,audio,warm)
        labels={k:method.predictions(targets[t],fixed,mix) for k,t in (("reference","filtered"),("distilled","group"))}
        power=mix[[0,0,1,1,2,3]].square().mean((-1,-2))
        scales=torch.maximum(paired.errors(labels["reference"],truth),.01*power).clamp_min(1e-9)
    row={"teacher_audio_sha256":checkpoint.state_sha256({"reference":labels["reference"],"distilled":labels["distilled"]})}
    for arm in method.RECIPE.arms:
        model=students[arm]
        opt=optimizers[arm]
        opt.zero_grad(set_to_none=True)
        voice=render(model,audio,warm)
        loss=method.objective(method.predictions(voice,fixed,mix),truth,labels[arm],scales)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite vocal distillation loss")
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(method.head_parameters(model).values(),1.,error_if_nonfinite=True)
        opt.step()
        row[arm]={"loss":float(loss.detach()),"gradient_norm":float(grad)}
    return row


def restore(path,students,opts,p,digest):
    state=paired.validated_payload(torch.load(path,map_location="cpu",weights_only=True),plan_sha256=digest,recipe=method.RECIPE)
    if (state["parents"]!=p["peers"] or state["base_state_sha256"]!=p["peers"]["vocals"]
            or state["steps"]!=len(p["schedule"]) or [r["address"] for r in state["history"]]!=p["schedule"][:state["step"]]
            or state["backend"]!=checkpoint._backend_state() or state["torch_version"]!=str(torch.__version__)
            or state["numpy_version"]!=np.__version__ or bool(state["rng"]["cuda"])!=(p["fit_device"]=="cuda")):
        raise ValueError("Saved vocal training runtime, parents or addresses differ")
    for arm in method.RECIPE.arms:
        paired.apply_heads(students[arm],state["arms"][arm]["parameters"],parameters=method.head_parameters)
        opts[arm].load_state_dict(state["arms"][arm]["adam"])
    checkpoint._restore_rng(state["rng"],state["backend"])
    return state["history"]


def fit(p,digest,out):
    device=p["fit_device"]
    tracks,_,drums,bass,vocals=systems(p,device)
    data={"plan_sha256":digest,"parents":p["peers"],"runtime":runtime(device)}
    run=out/"training.json"
    if run.is_file() and read(run)!=data:
        raise ValueError("Vocal fitting environment changed")
    save(run,data)
    students,opts=paired.new_students(vocals,**method.OPTIONS)
    path=out/"checkpoint.pt"
    hist=restore(path,students,opts,p,digest) if path.exists() else []
    seen=set()
    library={item["id"]:item for item in p["fit"]}
    for address in p["schedule"][len(hist):]:
        allowed(p)
        t=tracks[address["id"]]
        check_track(t,library[t.track_id])
        wave=read_audio(t,address["offset"],p,seen)
        if len(hist)==1:
            replay,ropts=paired.new_students(vocals,**method.OPTIONS)
            if restore(path,replay,ropts,p,digest)!=hist:
                raise ValueError("Vocal recovery history changed")
        stats=update(students,opts,vocals,drums,bass,wave,p["warmup_samples"],device)
        if len(hist)==1:
            if update(replay,ropts,vocals,drums,bass,wave,p["warmup_samples"],device)!=stats:
                raise ValueError("A resumed second optimizer update differs")
            for a in method.RECIPE.arms:
                if checkpoint.state_sha256(students[a].state_dict())!=checkpoint.state_sha256(replay[a].state_dict()):
                    raise ValueError("Recovered vocal parameters differ")
                left,right=opts[a].state_dict(),ropts[a].state_dict()
                if left["param_groups"]!=right["param_groups"] or left["state"].keys()!=right["state"].keys():
                    raise ValueError("Recovered Adam configuration differs")
                for k,slot in left["state"].items():
                    if any(not torch.equal(v,right["state"][k][n]) for n,v in slot.items()):
                        raise ValueError("Recovered Adam moments differ")
            save(out/"recovery.json",{"plan_sha256":digest,"first_sha256":sha(path),"step_two_exact":True})
            del replay,ropts
        hist.append({"address":address,**stats})
        paired.save_step(path,students,opts,p["peers"],p["peers"]["vocals"],digest,"four_views",len(p["schedule"]),hist,**method.OPTIONS)
        print("paired update",len(hist),t.name,flush=True)
    sealed={"plan_sha256":digest,"steps":len(hist),"checkpoint_sha256":sha(path),
            "states":{k:checkpoint.state_sha256(m.state_dict()) for k,m in students.items()}}
    endpoint=out/"endpoint.json"
    if endpoint.exists() and read(endpoint)!=sealed:
        raise ValueError("Sealed vocal student endpoints differ")
    save(endpoint,sealed)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("fit","score","report"))
    ap.add_argument("--plan",type=Path,required=True)
    ap.add_argument("--sha256",required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args=ap.parse_args()
    p=read(args.plan)
    addresses=[(a["id"],a["offset"]) for a in p["schedule"]]
    planned=[(a["id"],v) for a in p["fit"] for v in a["offsets"]]
    if (sha(args.plan)!=args.sha256 or p["schema"]!=method.RECIPE.schema or p["lr"]!=paired.LR
            or sorted(addresses)!=sorted(planned) or len(set(addresses))!=len(planned) or len(addresses)!=p["steps"]
            or {a["artist"] for a in p["fit"]}&{a["artist"] for a in p["transfer"]}
            or any(len({r["artist"] for r in p[g]})!=len(p[g]) for g in ("fit","transfer","development"))
            or any(sha(f)!=h for f,h in (p["source_bindings"]|p["input_bindings"]).items())):
        raise ValueError("Invalid vocal symmetry plan, artist split, schedule, or source")
    allowed(p)
    if args.stage=="fit" and args.device!=p["fit_device"]:
        raise ValueError("Use the registered fitting device")
    configure(p["seed"],args.device if args.stage!="report" else "cpu")
    args.output.mkdir(parents=True,exist_ok=True)
    from . import vocal_symmetry_evaluation as evaluation
    with record_lock(args.output/"run.lock"):
        if args.stage=="fit":fit(p,args.sha256,args.output)
        elif args.stage=="score":
            for panel in evaluation.PANELS:evaluation.score(p,args.sha256,args.output,args.device,panel)
        else:evaluation.report(p,args.sha256,args.output,args.device)
