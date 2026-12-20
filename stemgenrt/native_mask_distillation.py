"""Distill the two-pass estimate into the existing single-pass Bass spectral mask heads."""
import argparse
import copy
import hashlib
import os
from pathlib import Path
import sys

import torch

from . import bass_mask_pilot as paired, bass_vocal_training as recovery, checkpoint
from . import drum_conditioned_bass as cascade, fader_null, fader_training, source_consistency
from .bandwise_drum_blend import teacher_gain
from .joint_residual_training import check_track, read_audio
from .joint_teacher_training import configure,runtime
from .peer_readout_training import allowed,read,record_lock,sha
from .source_consistency_training import parameters
from .vocal_symmetry_training import systems

RECIPE = paired.PairedHeadRecipe("native-mask-distillation-v1", ("supervised","distilled"), ("frozen_two_pass",))
STEPS = 256
LR = 1e-5


def loss_terms(output, original, teacher, reference, mixture, drums, vocals, ref_other):
    """Return common physical supervision, matched waveform targets and guard losses."""
    pred, old, target, truth = (v.double() for v in (output, original, teacher, reference))
    power = lambda x: x.double().square().mean(dim=(-2,-1))
    floor = (.001*power(mixture)).clamp_min(1e-10)
    norm = power(old-truth).maximum(floor)
    old_other = mixture[0]-((drums+original[0])+vocals)
    new_other = mixture[0]-((drums+output[0])+vocals)
    loss_ref = .8*power(pred[0]-truth[0])/norm[0] + .2*power(new_other.double()-ref_other.double())/power(old_other.double()-ref_other.double()).maximum(floor[0])
    delta_scale = power(target-old[0]).maximum(floor[0])
    anchor,imitate = (power(pred[0]-w)/delta_scale for w in (old[0],target))
    guard = (.25*power(pred[1:]-truth[1:])/norm[1:] + .75*power(pred[1:]-old[1:])/floor[1:]).mean()
    return loss_ref,anchor,imitate,guard


def deploy(peers,path,digest,arm):
    if arm not in RECIPE.arms or sha(path)!=digest:
        raise ValueError("Wrong native mask arm or checkpoint")
    payload=paired.validated_payload(torch.load(path,map_location="cpu",weights_only=True),recipe=RECIPE,learning_rate=LR)
    if (payload["step"]!=STEPS or payload["steps"]!=STEPS or len(payload["rng"]["cuda"])!=1 or
            any(v["training_device"]!="cuda:0" for v in payload["history"]) or
            payload["base_state_sha256"]!=checkpoint.state_sha256(peers.state_dict()) or
            payload["parents"]!={k:checkpoint.state_sha256(m.state_dict()) for k,m in peers.items()}):
        raise ValueError("Incomplete or mismatched native mask training")
    result=copy.deepcopy(peers).eval().requires_grad_(False)
    paired.apply_heads(result,payload["arms"][arm]["parameters"],parameters=parameters)
    child=result["bass"].base
    initial=child.provenance["training_updates"]
    child.provenance.update(parent_training_updates=initial,training_updates=initial+STEPS,
        native_mask_distillation=dict(arm=arm,plan_sha256=payload["plan_sha256"],checkpoint_sha256=digest,updates=STEPS))
    return result


def step(p,tracks,base,students,optimizers,address,seen):
    allowed(p)
    device=next(base.parameters()).device
    if device.type!="cuda" or p["fit_device"]!="cuda" or torch.cuda.device_count()!=1:
        raise RuntimeError("Native mask updates require the registered CUDA GPU")
    item=tracks[address["id"]]
    check_track(item,address)
    material=read_audio(item,address["offset"],p,seen)
    mix,bass=material["mixture"],material["bass"];warm=p["warmup_samples"]
    waves=torch.stack((mix,bass,mix-bass)).to(device)
    truth=torch.stack((bass,bass,torch.zeros_like(bass)))[...,warm:].to(device)
    remaining=material["other"][...,warm:].to(device)
    audio_hash=hashlib.sha256(waves.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    with torch.no_grad():
        old=source_consistency.render_bass(base["bass"],waves,warm)
        _,dr,vo,deltas=cascade.outputs(base,mix[None],device)
        gain=p["teacher_gain"]
        target=old[0]+gain*deltas["second_pass"][0,:,warm:].to(device)
        dr,vo=dr[0,:,warm:].to(device),vo[0,:,warm:].to(device)
        frozen=checkpoint.state_sha256({"ordinary_teacher":target})
    reports={}
    for arm,student in students.items():
        opt=optimizers[arm];opt.zero_grad(set_to_none=True)
        out=source_consistency.render_bass(student["bass"],waves,warm)
        supervised,anchor,imitate,guards=loss_terms(out,old,target,truth,waves[...,warm:],dr,vo,remaining)
        loss=.8*(.25*supervised+.75*(imitate if arm=="distilled" else anchor))+.2*guards
        if not torch.isfinite(loss) or loss.device!=device:raise ArithmeticError("Invalid native mask training loss")
        loss.backward();trainable=tuple(parameters(student).values())
        if any(w.device!=device or w.grad is None or w.grad.device!=device for w in trainable):raise RuntimeError("Missing CUDA gradients")
        grad=torch.nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True);opt.step()
        if any(v.device!=device for s in opt.state.values() for v in s.values()):raise RuntimeError("Adam state left CUDA")
        reports[arm]=dict(supervised=float(supervised.detach()),null=float(imitate.detach()),parent_anchor=float(anchor.detach()),
                          guards=float(guards.detach()),loss=float(loss.detach()),gradient_norm=float(grad))
    return dict(address=address,training_device=str(device),audio_sha256=audio_hash,teacher_sha256=frozen,arms=reports)


def load_deployed(p,plan_sha,peers,path,digest,arm):
    if sha(path)!=digest:raise ValueError("Changed single-pass checkpoint")
    identity=torch.load(path,map_location="cpu",weights_only=True)
    if identity["plan_sha256"]!=plan_sha or identity["parents"]!=p["peers"]:raise ValueError("Wrong paired training plan")
    return deploy(peers,path,digest,arm)


def render(peers,waves,device):
    drums,bass,vocals=[cascade.stream(peers[k],waves,device) for k in fader_null.SOURCES[:3]]
    return torch.stack((drums,bass,vocals,waves-((drums+bass)+vocals)),1)


def main():
    from . import native_mask_evaluation as evaluation
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("fit","replay","score","report","export"))
    parser.add_argument("--plan",type=Path,required=True);parser.add_argument("--sha256",required=True);parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--panel",choices=("development","transfer"));parser.add_argument("--arm",choices=RECIPE.arms)
    parser.add_argument("--onnx",type=Path)
    a=parser.parse_args();p=read(a.plan)
    if (sha(a.plan)!=a.sha256 or p["schema"]!=RECIPE.schema or p["fit_device"]!="cuda" or p["lr"]!=LR or p["steps"]!=STEPS or
            len(p["schedule"])!=STEPS or len({x["artist"] for x in p["schedule"]})!=32 or p["schedule"]!=read(p["addresses"]["path"])["schedule"] or
            (a.panel is not None)!=(a.stage=="score") or (a.stage=="export")!=(a.arm is not None and a.onnx is not None) or
            any(sha(f)!=h for f,h in (p["source_bindings"]|p["input_bindings"]).items())):
        raise ValueError("Changed native mask training plan or arguments")
    allowed(p);a.output.mkdir(parents=True,exist_ok=True)
    if a.stage=="report":
        evaluation.report(p,a.sha256,a.output)
        return
    if a.stage=="export":
        from .independent import IndependentStems
        from .independent_export import export_fp32
        ep=read(a.output/"endpoint.json");assert ep["plan_sha256"]==a.sha256
        peers=fader_null.peer_models(systems(p,"cpu"))
        trained=load_deployed(p,a.sha256,peers,a.output/"paired.pt",ep["checkpoint_sha256"],a.arm)
        export_fp32(IndependentStems(**dict(trained.items())).eval(),a.onnx)
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"]:
        raise RuntimeError("Registered training GPU unavailable")
    device=recovery.training_device(p);configure(p["seed"],device)
    if runtime(device)!=p["training_runtime"] or teacher_gain(p,device)!=p["teacher_gain"]:raise ValueError("Changed runtime or teacher")
    children=systems(p,device)
    if a.stage=="score":evaluation.assess(p,a.sha256,a.output,children,a.panel)
    else:
        with record_lock(a.output/"fit.lock"):
            fader_training.fit(p,a.sha256,a.output,children,STEPS,replay=a.stage=="replay",protocol=sys.modules[__name__])


if __name__=="__main__":main()
