"""Matched GPU fine-tunes on real fader automation with optional output-difference supervision."""
import argparse
import copy
import hashlib
import os
import sys
from pathlib import Path

import torch

from . import bass_mask_pilot as paired, bass_vocal_training as recovery, checkpoint, fader_null as fader
from .banded import BandSeparator
from .filtered_bass import FilteredBassSeparator
from .joint_residual_training import check_track, read_audio
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, record_lock, save, sha
from .specialist import SpecialistSeparator
from .vocal_symmetry_training import systems

RECIPE = paired.PairedHeadRecipe("bass-fader-null-supervision-v1", ("supervised","difference"), ("bass_fader",))
STEPS = 192
LR = 3e-5
NULL_WEIGHT = .25
GUARDS = ("bass_solo","bass_absent","vocals_solo","vocals_absent")


def parameters(peers):
    if (tuple(peers)!=fader.SOURCES[:3] or type(peers["drums"]) is not SpecialistSeparator
            or type(peers["bass"]) is not FilteredBassSeparator or type(peers["vocals"]) is not BandSeparator):
        raise ValueError("Require the registered Drums, filtered Bass and Vocals specialists")
    prefixes=("drums.backbone.mask_heads.","drums.waveform_decode.","bass.base.backbone.mask_heads.","vocals.backbone.mask_heads.")
    result={name:w for name,w in peers.named_parameters() if name.startswith(prefixes)}
    if any(not any(name.startswith(key) for name in result) for key in prefixes):
        raise ValueError("Missing one of the registered output decoders")
    return result


def deploy(peers,path,digest,arm):
    if arm not in RECIPE.arms or sha(path)!=digest:
        raise ValueError("Invalid fader checkpoint or arm")
    payload=paired.validated_payload(torch.load(path,map_location="cpu",weights_only=True),recipe=RECIPE,learning_rate=LR)
    hashes={k:checkpoint.state_sha256(m.state_dict()) for k,m in peers.items()}
    if (payload["base_state_sha256"]!=checkpoint.state_sha256(peers.state_dict()) or payload["parents"]!=hashes
            or payload["step"]!=STEPS or payload["steps"]!=STEPS or len(payload["rng"]["cuda"])!=1
            or any(row.get("training_device")!="cuda:0" for row in payload["history"])):
        raise ValueError("Fader deployment requires both completed GPU fits and their original specialists")
    models=copy.deepcopy(peers).eval().requires_grad_(False)
    paired.apply_heads(models,payload["arms"][arm]["parameters"],parameters=parameters)
    for stem, child in models.items():
        specialist = child.base if stem == "bass" else child
        previous = specialist.provenance["training_updates"]
        specialist.provenance.update(parent_training_updates=previous, training_updates=previous+STEPS,
            fader_training={"arm":arm,"checkpoint_sha256":digest,"plan_sha256":payload["plan_sha256"],
                            "parents":hashes,"updates":STEPS})
    return models


def inputs(p,tracks,address,seen,device):
    track=tracks[address["id"]];check_track(track,address)
    media=read_audio(track,address["offset"],p,seen)
    warm=p["warmup_samples"]
    if fader.find_event(media["bass"],media["drums"],warm)!=address["event"]:
        raise ValueError("The registered note or drum transient changed")
    src=torch.stack([media[k] for k in fader.SOURCES])
    mix=media["mixture"]
    waves,delta,gain=fader.intervention(mix,src[1],address["event"])
    reference=src*gain
    second=reference.clone();second[1]+=delta
    guard=address["guard"];stem=1 if guard.startswith("bass_") else 2
    if guard.endswith("_solo"):
        auxiliary=torch.zeros_like(reference);auxiliary[stem]=reference[stem];view=reference[stem]
    else:
        auxiliary=reference.clone();auxiliary[stem].zero_();view=waves[0]-reference[stem]
    audio=torch.cat((waves,view[None]),dim=0)
    truths=torch.stack((reference,second,auxiliary))[...,warm:]
    digest=hashlib.sha256()
    for tensor in (audio,truths,delta):
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return audio.to(device),truths.to(device),delta[...,warm:].to(device),dict(waveforms_and_targets_sha256=digest.hexdigest(),common_gain=float(gain))


def losses(outputs,truths,delta,scales):
    err=outputs.double()-truths.double()
    by_view=(err.square().mean((-2,-1))/scales).mean(1)
    ordinary=(by_view*by_view.new_tensor([.4,.4,.2])).sum()
    change=outputs[1].double()-outputs[0].double()
    target=torch.zeros_like(change);target[1]=delta.double()
    null=(change-target).square().sum()/delta.double().square().sum().clamp_min(1e-10)
    return ordinary,null


def step(p,tracks,base,students,opts,address,seen):
    allowed(p)
    device=next(base.parameters()).device
    if device.type!="cuda" or p["fit_device"]!="cuda":
        raise ValueError("Fader optimizer updates require the registered GPU")
    waves,truth,delta,identity=inputs(p,tracks,address,seen,device);warm=p["warmup_samples"]
    with torch.no_grad():
        original=fader.render(base,waves,warm)
        scale=(original.double()-truth.double()).square().mean((-2,-1))
        floor=.01*waves[...,warm:].double().square().mean((-2,-1))
        scale=scale.maximum(floor[:,None]).clamp_min(1e-10)
    reports={}
    for arm,student in students.items():
        opt=opts[arm];opt.zero_grad(set_to_none=True)
        out=fader.render(student,waves,warm)
        supervised,null=losses(out,truth,delta,scale)
        loss=supervised+NULL_WEIGHT*null if arm=="difference" else supervised
        if loss.device!=device or not torch.isfinite(loss):raise ArithmeticError("Invalid fader validation or CUDA objective")
        loss.backward()
        params=tuple(parameters(student).values())
        if any(w.device!=device or w.grad is None or w.grad.device!=device for w in params):
            raise RuntimeError("Fader parameters or gradients left CUDA")
        grad=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        if any(v.device!=device for s in opt.state.values() for v in s.values()):
            raise RuntimeError("Fader Adam moments left CUDA")
        reports[arm]=dict(supervised=float(supervised.detach()),null=float(null.detach()),loss=float(loss.detach()),gradient_norm=float(grad))
    return dict(address=address,audio=identity,training_device=str(device),arms=reports)


def signatures(models,opts,select=parameters):
    out={}
    for arm,m in models.items():
        slots={name+"/"+k:t for name,w in select(m).items() for k,t in opts[arm].state[w].items()}
        out[arm]=dict(parameters=checkpoint.state_sha256(select(m)),adam=checkpoint.state_sha256(slots))
    return out


def fit(plan,digest,out,systems_,limit,*,replay=False,protocol=None,initial_heads=None):
    protocol = sys.modules[__name__] if protocol is None else protocol
    base=fader.peer_models(systems_)
    if next(base.parameters()).device.type!="cuda" or not torch.cuda.is_available():
        raise ValueError("Fader fitting requires CUDA")
    options=dict(recipe=protocol.RECIPE,parameters=protocol.parameters,learning_rate=protocol.LR)
    models,opts=paired.new_students(base,**options,capturable=True)
    if initial_heads is not None:
        for model in models.values():
            paired.apply_heads(model,initial_heads,parameters=protocol.parameters)
    initial=checkpoint.state_sha256(base.state_dict())
    recovery.check_runtime(plan,digest,out,create=not replay)
    saved=out/"paired.pt";first=out/"step-one.pt"
    path=first if replay else saved
    hist=[];seen=set()
    if path.exists():
        hist=paired.restore_students(path,models,opts,plan_sha256=digest,target=protocol.RECIPE.targets[0],parents=plan["peers"],
            base_state_sha256=initial,schedule=plan["schedule"],runtime_device="cuda",**options)
        print("Restored both GPU models at",len(hist),flush=True)
    def second():return dict(plan_sha256=digest,update=hist[-1],states=signatures(models,opts,protocol.parameters))
    if replay:
        if len(hist)!=1 or sha(first)!=read(out/"endpoint.json")["first_sha256"]:raise ValueError("First checkpoint differs")
        hist.append(protocol.step(plan,systems_[0],base,models,opts,plan["schedule"][1],seen))
        if second()!=read(out/"step-two.json"):raise ValueError("Second optimizer update did not reproduce exactly")
        save(out/"recovery-verification.json",dict(plan_sha256=digest,first_sha256=sha(first),second_update_exact=True,states=signatures(models,opts,protocol.parameters),device="cuda"))
        return
    if len(hist)==1:recovery.first_checkpoint(saved,first)
    if len(hist)==2:save(out/"step-two.json",second())
    for i,addr in enumerate(plan["schedule"][len(hist):limit],len(hist)+1):
        row=protocol.step(plan,systems_[0],base,models,opts,addr,seen);hist.append(row)
        first_arm,second_arm=protocol.RECIPE.arms
        if i==1 and any(row["arms"][first_arm][k]!=row["arms"][second_arm][k] for k in ("supervised","null")):
            raise ValueError("Matched models did not start at identical output waveforms")
        if i<=2 or i%4==0 or i==limit:
            paired.save_step(saved,models,opts,plan["peers"],initial,digest,protocol.RECIPE.targets[0],protocol.STEPS,hist,recipe=protocol.RECIPE,parameters=protocol.parameters)
            if i==1:recovery.first_checkpoint(saved,first)
            if i==2:save(out/"step-two.json",second())
        print("Paired CUDA update",i,addr["artist"],flush=True)
    if len(hist)==protocol.STEPS:
        digest_weights=sha(saved)
        states={}
        for arm in protocol.RECIPE.arms:
            chk=protocol.deploy(base,saved,digest_weights,arm)
            states[arm]={s:checkpoint.state_sha256(m.state_dict()) for s,m in chk.items()}
            if states[arm]!={s:checkpoint.state_sha256(m.state_dict()) for s,m in models[arm].items()}:
                raise ValueError("Deployment differs from the CUDA endpoint")
        save(out/"endpoint.json",dict(plan_sha256=digest,checkpoint_sha256=digest_weights,first_sha256=sha(first),
             runtime_sha256=sha(out/"fit-identity.json"),steps=protocol.STEPS,device="cuda",arms=states))


def check_plan(p,digest,path):
    if (sha(path)!=digest or p["schema"]!=RECIPE.schema or p["steps"]!=STEPS or p["lr"]!=LR or p["null_weight"]!=NULL_WEIGHT
            or p["fit_device"]!="cuda" or len(p["schedule"])!=STEPS or p["schedule"]!=read(p["fit_events"]["path"])["schedule"]
            or any(sha(f)!=h for f,h in (p["source_bindings"]|p["input_bindings"]).items())):
        raise ValueError("Fader plan, schedule, contents or device identity changed")
    fit={v["artist"] for v in p["schedule"]}
    assessed=[v["artist"] for panel in ("transfer","development") for v in p[panel]]
    if fit.intersection(assessed) or len(set(assessed))!=len(assessed):
        raise ValueError("Fitting and assessment artists must be disjoint")
    allowed(p)


def main():
    from . import fader_evaluation as evaluation
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("fit","replay","score","report"))
    ap.add_argument("--plan",type=Path,required=True);ap.add_argument("--sha256",required=True);ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--stop-after",type=int,default=STEPS);ap.add_argument("--panel",choices=("transfer","development"))
    a=ap.parse_args();p=read(a.plan);check_plan(p,a.sha256,a.plan);a.output.mkdir(exist_ok=True,parents=True)
    if not 1<=a.stop_after<=STEPS or (a.stage!="fit" and a.stop_after!=STEPS) or (a.stage=="score")!=(a.panel is not None):
        ap.error("Invalid fader stage options")
    if a.stage=="report":
        evaluation.report(p,a.sha256,a.output);return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"]:raise ValueError("The registered GPU was not selected")
    device=recovery.training_device(p);configure(p["seed"],device)
    if runtime("cuda")!=p["training_runtime"]:raise ValueError("Registered CUDA runtime differs")
    models=systems(p,device)
    if a.stage=="score":evaluation.collect(p,a.sha256,a.output,models,a.panel)
    else:
        with record_lock(a.output/"fit.lock"):fit(p,a.sha256,a.output,models,a.stop_after,replay=a.stage=="replay")

if __name__=="__main__":main()
