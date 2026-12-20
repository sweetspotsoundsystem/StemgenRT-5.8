"""Matched GPU-only Bass fits using a registered physical source transformation."""
import argparse
import copy
import hashlib
import os
from pathlib import Path
import sys

import torch

from . import bass_mask_pilot as paired, bass_vocal_training as recovery, checkpoint
from . import fader_evaluation, fader_training, source_consistency as method
from .filtered_bass import FilteredBassSeparator
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, record_lock, sha
from .vocal_symmetry_training import systems

RECIPE = paired.PairedHeadRecipe("bass-source-consistency-v1", ("supervised", "difference"), ("bass_source_response",))
STEPS = 96
LR = 3e-6
CONTRAST_WEIGHT = .20


def parameters(peers):
    if type(peers["bass"]) is not FilteredBassSeparator:
        raise ValueError("Require the original filtered Bass specialist")
    return {"bass.base."+n: w for n,w in paired.mask_parameters(peers["bass"].base).items()}


def deploy(peers, path, digest, arm):
    if arm not in RECIPE.arms or sha(path) != digest:
        raise ValueError("Wrong Bass arm or checkpoint identity")
    payload = paired.validated_payload(torch.load(path,map_location="cpu",weights_only=True),recipe=RECIPE,learning_rate=LR)
    parents = {k:checkpoint.state_sha256(m.state_dict()) for k,m in peers.items()}
    if (payload["base_state_sha256"] != checkpoint.state_sha256(peers.state_dict()) or payload["parents"] != parents or
            payload["step"] != STEPS or payload["steps"] != STEPS or len(payload["rng"]["cuda"]) != 1 or
            any(x["training_device"] != "cuda:0" for x in payload["history"]) or
            len({x["source_transform"] for x in payload["history"]}) != 1 or
            payload["history"][0]["source_transform"] not in ("sustain","polarity")):
        raise ValueError("Require both completed CUDA fits and their original parent")
    result = copy.deepcopy(peers).eval().requires_grad_(False)
    paired.apply_heads(result,payload["arms"][arm]["parameters"],parameters=parameters)
    specialist = result["bass"].base
    previous = specialist.provenance["training_updates"]
    specialist.provenance.update(parent_training_updates=previous,training_updates=previous+STEPS,
        source_consistency={"checkpoint_sha256":digest,"plan_sha256":payload["plan_sha256"],"arm":arm,"updates":STEPS,
                            "method":payload["history"][0]["source_transform"],"parents":parents})
    return result


def step(plan, tracks, base, students, optimizers, address, seen):
    allowed(plan)
    device = next(base.parameters()).device
    if device.type != "cuda" or plan["fit_device"] != "cuda" or torch.cuda.device_count() != 1:
        raise RuntimeError("The registered CUDA device must perform every optimizer update")
    waves, truths, active, gain = method.inputs(plan,tracks,address,seen)
    fingerprint = hashlib.sha256()
    for tensor in (waves,truths,active):
        fingerprint.update(tensor.contiguous().numpy().tobytes())
    waves, truths, active = waves.to(device), truths.to(device), active.to(device)
    warm = plan["warmup_samples"]
    with torch.no_grad():
        parent = method.render_bass(base["bass"],waves,warm)
        reference = (parent.double()-truths).square().mean((-2,-1))
        floor = .0001*waves[...,warm:].double().square().mean((-2,-1))
        scales = reference.maximum(floor).clamp_min(1e-10)
        # Always anchor the contrast scale in the unchanged parent's response on this passage.
        change_floor = .001*truths[:4,:,active].double().square().mean()
        contrast_scale = method.contrast_energy(parent,active,plan["method"]).maximum(change_floor).clamp_min(1e-10)
    reports = {}
    for arm,student in students.items():
        allowed(plan)
        opt = optimizers[arm]; opt.zero_grad(set_to_none=True)
        output = method.render_bass(student["bass"],waves,warm)
        supervised, raw = method.loss_terms(output,truths,active,plan["method"],scales)
        contrast = raw / contrast_scale
        objective = supervised + CONTRAST_WEIGHT * contrast if arm == "difference" else supervised
        if objective.device != device or not torch.isfinite(objective):
            raise ArithmeticError("Nonfinite or non-CUDA Bass training objective")
        objective.backward()
        fitted = tuple(parameters(student).values())
        if any(p.device != device or p.grad is None or p.grad.device != device for p in fitted):
            raise RuntimeError("Bass parameters and gradients must stay on CUDA")
        grad = torch.nn.utils.clip_grad_norm_(fitted,1.,error_if_nonfinite=True)
        opt.step()
        if any(t.device != device for state in opt.state.values() for t in state.values()):
            raise RuntimeError("Adam state left the registered GPU")
        reports[arm] = dict(supervised=float(supervised.detach()),null=float(contrast.detach()),
                            raw_contrast=float(raw.detach()),loss=float(objective.detach()),gradient_norm=float(grad))
    return dict(address=address,source_transform=plan["method"],training_device=str(device),arms=reports,audio_sha256=fingerprint.hexdigest(),
                common_gain=gain,active_samples=int(active.sum()))


def check_plan(plan,digest,path):
    if (sha(path)!=digest or plan["schema"]!=RECIPE.schema or plan["fit_device"]!="cuda" or
            plan["method"] not in ("sustain","polarity") or plan["steps"]!=STEPS or plan["lr"]!=LR or
            plan["contrast_weight"]!=CONTRAST_WEIGHT or len(plan["schedule"])!=STEPS or
            plan["schedule"]!=read(plan["addresses"]["path"])["schedules"][plan["method"]]):
        raise ValueError("Changed source consistency recipe, schedule or numerical settings")
    if any(sha(f)!=h for f,h in (plan["source_bindings"]|plan["input_bindings"]).items()):
        raise ValueError("Registered training sources or inputs changed")
    held=[r["artist"] for label in ("development","transfer") for r in plan[label]]
    if len(set(held))!=len(held) or {r["artist"] for r in plan["schedule"]}.intersection(held):
        raise ValueError("Training and assessment require separate artists")
    allowed(plan)


def main():
    from . import source_consistency_evaluation as evaluation
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("fit","replay","score","report"))
    parser.add_argument("--plan",required=True,type=Path); parser.add_argument("--sha256",required=True)
    parser.add_argument("--output",required=True,type=Path); parser.add_argument("--stop-after",type=int,default=STEPS)
    parser.add_argument("--panel",choices=("development","transfer"))
    args = parser.parse_args()
    p=read(args.plan);check_plan(p,args.sha256,args.plan)
    if not 1<=args.stop_after<=STEPS or (args.stage!="fit" and args.stop_after!=STEPS) or ((args.stage=="score")!=(args.panel is not None)):
        parser.error("Invalid stage arguments")
    args.output.mkdir(exist_ok=True,parents=True)
    if args.stage=="report":
        evaluation.report(p,args.sha256,args.output)
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"]:
        raise RuntimeError("Registered GPU is unavailable")
    device=recovery.training_device(p);configure(p["seed"],device)
    if runtime(device)!=p["training_runtime"]:
        raise RuntimeError("Different numerical runtime")
    children=systems(p,device)
    protocol=sys.modules[__name__]
    if args.stage=="score":
        fader_evaluation.collect(p,args.sha256,args.output,children,args.panel,training=protocol,challenge=evaluation.challenge)
    else:
        with record_lock(args.output/"fit.lock"):
            fader_training.fit(p,args.sha256,args.output,children,args.stop_after,replay=args.stage=="replay",protocol=protocol)

if __name__=="__main__":
    main()
