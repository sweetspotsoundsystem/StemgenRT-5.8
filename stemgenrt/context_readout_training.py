"""Counter-addressed CUDA training of shared-stereo, bounded waveform corrections."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from . import bass_vocal_coupling as waves, bass_vocal_training as audio, checkpoint, context_readout as method
from .bounded_readout_training import fit_or_replay
from .joint_teacher_training import configure
from .mask_teacher_training import render
from .peer_readout_training import allowed,read,record_lock,sha
from .vocal_symmetry_training import systems


def rank(seed,*fields):
    return int.from_bytes(hashlib.sha256(json.dumps([seed,*fields],separators=(",",":")).encode()).digest(),"big")


def training_artists(tracks,artists,excluded,length,seed):
    """Use 24 distinct physical addresses per artist, distributed over their eligible recordings."""
    result=[]
    for artist in artists:
        items=[t for t in tracks if t["artist"]==artist["artist"]]
        candidates={}
        for item in items:
            grid=np.arange(0,item["frames"]-length+1,128,dtype=np.int64)
            for offset in excluded.get(item["id"],()):
                grid=grid[np.abs(grid-offset)>=length]
            if len(grid)>=24:
                candidates[item["id"]]=grid
        ids=sorted(candidates,key=lambda key:rank(seed,"recording",key))
        if not ids:
            raise ValueError("No eligible recording for "+artist["artist"])
        selected=[ids[i%len(ids)] for i in range(24)]
        clips=[]
        for key in sorted(set(selected)):
            bins=np.array_split(candidates[key],selected.count(key))
            for i,part in enumerate(bins):
                clips.append({"id":key,"offset":int(part[rank(seed,"crop",key,i)%len(part)])})
        result.append({"artist":artist["artist"],"root":artist["root"],"clips":clips})
    return result


def schedule(items,seed):
    native=[]
    mixed=[]
    for root in sorted({r["root"] for r in items}):
        group=sorted((r for r in items if r["root"]==root),key=lambda r:rank(seed,"artist",r["artist"]))
        if len(group)<2 or any(len(r["clips"])!=24 for r in group):
            raise ValueError("Require distinct artists and 24 original crops per artist")
        for i,r in enumerate(group):
            for j,clip in enumerate(r["clips"]):
                other=group[(i+1+j%(len(group)-1))%len(group)]
                native.append(dict(clip,donor=None))
                mixed.append(dict(clip,donor=other["clips"][(j+1)%24]))
    for k,records in enumerate((native,mixed)):
        records.sort(key=lambda r:rank(seed,"order",k,r["id"],r["offset"]))
        for i,r in enumerate(records):
            r["guard"]=audio.GUARDS[(i+2*k)%4]
    return [x for pair in zip(native,mixed,strict=True) for x in pair]


def students(device):
    if device.type!="cuda" or not torch.cuda.is_available():
        raise ValueError("Contextual waveform optimization requires CUDA")
    models={k:method.ContextReadout(k,device=device) for k in method.RECIPE.arms}
    models["context"].load_state_dict(models["current"].state_dict())
    opts={k:torch.optim.Adam(v.parameters(),lr=method.LR,foreach=False,capturable=True) for k,v in models.items()}
    return models,opts


def signatures(models,opts):
    result={}
    for k,model in models.items():
        slots={name+"/"+field:value for name,param in model.named_parameters()
               for field,value in opts[k].state[param].items()}
        result[k]={"readout":checkpoint.state_sha256(method.parameters(model)),"adam":checkpoint.state_sha256(slots)}
    return result


def directional_loss(unit,radii,errors):
    interior=errors.detach().unflatten(-1,(-1,128)).clone()
    interior[...,0]=0
    interior[...,-1]=0
    norm=interior.square().sum((2,4),keepdim=True).sqrt()
    target=interior/torch.maximum(radii,norm).clamp_min(1e-8)
    active=((norm>1e-7)&(radii>1e-7)).squeeze(2).squeeze(-1)
    error=(unit-target).square().sum((2,4))
    per_view=(error*active).sum((0,2))/active.sum((0,2)).clamp_min(1)
    return (per_view*unit.new_tensor([.7,.2,.1])).sum()


def step(p,base,pair,models,opts,items,address,seen):
    allowed(p)
    device=next(pair.parameters()).device
    if device.type!="cuda" or p["fit_device"]!="cuda":
        raise ValueError("Contextual waveform optimization requires CUDA parents")
    wave,bt,vt,ot,identity=audio.materialize(p,base,items,address,seen)
    warm=p["warmup_samples"]
    wave=wave.to(device)
    bt,vt,ot=(s[...,warm:].to(device) for s in (bt,vt,ot))
    mix=wave[...,warm:]
    past=wave[...,warm-method.HISTORY:warm]
    with torch.no_grad():
        bass,vocals=waves.emit(pair,wave,warm)
        drums=render(base[2],wave,warm)
        errors=torch.stack((bt-bass,vt-vocals))
    reports={}
    for k,model in models.items():
        opt=opts[k]
        opt.zero_grad(set_to_none=True)
        unit=model.direction(mix,drums,bass,vocals,past)
        b,v,radii=model.apply_direction(mix,bass,vocals,unit)
        physical,_=waves.components(b,v,bass,vocals,drums[:2],mix,bt,vt,ot,"coupled")
        supervised=directional_loss(unit,radii,errors)
        loss=.6*supervised+.4*physical
        if loss.device!=device or not torch.isfinite(loss):
            raise ArithmeticError("Nonfinite CUDA loss")
        loss.backward()
        if any(param.grad is None or param.grad.device!=device or param.device!=device for param in model.parameters()):
            raise RuntimeError("A contextual waveform gradient left the GPU")
        gradient=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if any(x.device!=device for state in opt.state.values() for x in state.values()):
            raise RuntimeError("A contextual Adam slot left the GPU")
        reports[k]={"loss":float(loss.detach()),"direction_loss":float(supervised.detach()),
                    "waveform_loss":float(physical.detach()),"gradient_norm":float(gradient)}
    return {"address":address,"audio":identity,"training_device":str(device),"arms":reports}


def run_study(method,make_students,take_step,evaluation,description,*,extra_model=None,parent_key="peers"):
    ap=argparse.ArgumentParser(description=description)
    ap.add_argument("stage",choices=("fit","replay","score","report"))
    ap.add_argument("--plan",type=Path,required=True)
    ap.add_argument("--sha256",required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--stop-after",type=int,default=method.STEPS)
    ap.add_argument("--panel",choices=("transfer","development","fresh"))
    a=ap.parse_args()
    p=read(a.plan)
    if (sha(a.plan)!=a.sha256 or p["schema"]!=method.RECIPE.schema or p["steps"]!=method.STEPS
            or p["lr"]!=method.LR or p["fit_device"]!="cuda" or len(p["schedule"])!=method.STEPS
            or p["schedule"]!=schedule(p["fit"],p["seed"])
            or any(sha(f)!=v for f,v in (p["source_bindings"]|p["input_bindings"]).items())):
        raise ValueError("Contextual model protocol or registered training inputs changed")
    artists=[r["artist"] for name in ("fit","transfer","development","fresh") for r in p[name]]
    if len(set(artists))!=len(artists) or (a.stage=="score")!=(a.panel is not None) or not 1<=a.stop_after<=method.STEPS or a.stage!="fit" and a.stop_after!=method.STEPS:
        raise ValueError("Overlapping artist panels or invalid stage")
    allowed(p)
    a.output.mkdir(exist_ok=True,parents=True)
    if a.stage=="report":
        evaluation.report(p,a.sha256,a.output)
        return
    device=audio.training_device(p)
    configure(p["seed"],device)
    models=systems(p,device)
    if extra_model is not None:
        models=(*models,extra_model(p,device))
    if a.stage=="score":
        evaluation.collect(p,a.sha256,a.output,models,a.panel)
    else:
        with record_lock(a.output/"fit.lock"):
            fit_or_replay(p,a.sha256,a.output,models,a.stage,a.stop_after,method=method,make_students=make_students,
                          take_step=take_step,state_signatures=signatures,track_key="fit_tracks",parent_key=parent_key)


def main():
    from . import context_readout_evaluation as evaluation
    run_study(method,students,step,evaluation,__doc__)


if __name__=="__main__":
    main()
