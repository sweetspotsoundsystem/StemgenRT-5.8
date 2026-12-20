"""Fit the shared native Bass recurrent specialist through the deployed two-pass cascade."""
import argparse
import copy
from contextlib import contextmanager
import os
from pathlib import Path
import sys

import torch

from . import bass_mask_pilot as paired, bass_vocal_training as recovery, checkpoint
from . import drum_conditioned_bass as cascade, fader_null, fader_training, source_consistency
from . import task_trained_drums as physical
from .bandwise_drum_blend import teacher_gain
from .joint_residual_training import check_track,read_audio
from .joint_teacher_training import configure,runtime
from .peer_readout_training import allowed,read,record_lock,save,sha
from .rhythm_exchange_schedule import make_schedule
from .vocal_symmetry_training import systems

RECIPE=paired.PairedHeadRecipe("shared-bass-cascade-training-v1",("direct_objective","deployed_objective"),("shared_bass",))
STEPS,LR=2048,2e-5


def schedule(tracks,held,seed,warm,scored):
    rows=make_schedule(tracks,held,seed,STEPS,warm,scored)
    return [{k:v for k,v in row.items() if k in ("id","name","root","artist","offset")} |
            {"guard":("bass_solo","bass_absent")[(i//2+i%2)%2]} for i,row in enumerate(rows)]


def parameters(peers):
    if tuple(peers)!=fader_null.SOURCES[:3] or peers["bass"].base.sources!=("bass",):
        raise ValueError("The registered three native specialists are required")
    trunk=peers["bass"].base.backbone
    index=trunk.layers-1
    prefixes=tuple("bass.base.backbone."+s for s in ("mask_heads.",f"local.{index}.",f"global_memory.{index}."))
    params={k:t for k,t in peers.named_parameters() if k.startswith(prefixes)}
    if index<0 or any(not any(k.startswith(pre) for k in params) for pre in prefixes):
        raise ValueError("Missing local or global recurrence or Bass decoder")
    return params


def views(media,guard):
    if guard not in ("bass_solo","bass_absent"):
        raise ValueError("Unknown Bass intervention")
    mix,bass,other=(media[k] for k in ("mixture","bass","other"))
    solo=guard=="bass_solo"
    return (torch.stack((mix,-mix,bass if solo else mix-bass)),torch.stack((bass,-bass,bass if solo else torch.zeros_like(bass))),
            torch.stack((other,-other,torch.zeros_like(other) if solo else other)))


def capture(child,waves,drums,warm,gain,*,return_gate=False):
    responses=physical.aligned_output(child,torch.cat((waves,waves-drums)),warm)
    first,second=responses.chunk(2)
    gate=cascade.activity(waves,first,waves.device,output_device=waves.device)[:,None,warm:]
    direct,conditioned=first[...,warm:],second[...,warm:]
    actual=direct+gain*(gate*(conditioned-direct))
    if return_gate:return direct,actual,conditioned,gate
    return direct,actual,conditioned


@contextmanager
def trainable_stream(child):
    heads=child.base.backbone.mask_heads
    old_modes=[(m,m.training) for m in heads.modules()]
    try:
        # Group each band's frame coordinates in one GEMM during mask backpropagation.
        heads.train(True)
        with physical.input_gradient(child):yield
    finally:
        for m,mode in old_modes:m.training=mode


def objective(bass,baseline,mix,drums,vocals,target,other):
    power=lambda x:x.double().square().mean((-2,-1))
    floor=(.001*power(mix)).clamp_min(1e-10)
    original_other=mix-((drums+baseline)+vocals)
    remaining=mix-((drums+bass)+vocals)
    weights=bass.new_tensor([.425,.425,.15],dtype=torch.float64)
    b=(power(bass.double()-target)/power(baseline.double()-target).maximum(floor)).dot(weights)
    o=(power(remaining.double()-other)/power(original_other.double()-other).maximum(floor)).dot(weights)
    return .7*b+.3*o,b,o


def step(p,tracks,base,students,optimizers,address,seen):
    allowed(p);device=next(base.parameters()).device
    if (device.type!="cuda" or p["fit_device"]!="cuda" or torch.cuda.device_count()!=1
            or os.environ["CUDA_VISIBLE_DEVICES"]!=p["gpu_uuid"]):
        raise RuntimeError("Shared Bass training requires the registered CUDA GPU")
    track=tracks[address["id"]];check_track(track,address)
    material=read_audio(track,address["offset"],p|{"scored_samples":p["train_scored_samples"]},seen)
    waves,bass,other=views(material,address["guard"])
    audio_sha=checkpoint.state_sha256({"waves":waves,"bass":bass,"other":other})
    warm=p["warmup_samples"];waves=waves.to(device)
    with torch.no_grad():
        d=physical.aligned_output(base["drums"],waves,warm)
        v=source_consistency.render_bass(base["vocals"],waves,warm)
        old,teacher,_=capture(base["bass"],waves,d,warm,p["teacher_gain"])
        common=(waves[...,warm:],d[...,warm:],v,bass[...,warm:].to(device),other[...,warm:].to(device))
    reports={}
    for arm,student in students.items():
        opt=optimizers[arm];opt.zero_grad(set_to_none=True)
        with trainable_stream(student["bass"]):
            direct,actual,conditioned,gate=capture(student["bass"],waves,d,warm,p["teacher_gain"],return_gate=True)
            direct_loss,db,do=objective(direct,old,*common)
            final_loss,fb,fo=objective(actual,teacher,*common)
            loss=final_loss if arm=="deployed_objective" else direct_loss
            if loss.device!=device or not torch.isfinite(loss):
                raise ArithmeticError("Invalid native Bass training objective")
            diagnostic={}
            if arm=="deployed_objective" and address in p["schedule"][:2]:
                # The learned activity path also depends on the full first waveform.
                total,first,second=torch.autograd.grad(final_loss,(actual,direct,conditioned),retain_graph=True)
                expected_second=(total*p["teacher_gain"])*gate
                expected_first=total-expected_second
                torch.testing.assert_close(first,expected_first,rtol=2e-6,atol=1e-12)
                torch.testing.assert_close(second,expected_second,rtol=2e-6,atol=1e-12)
                diagnostic["two_output_gradient_norms"]=[g.double().norm().item() for g in (first,second)]
                diagnostic["gate_peak"]=gate.amax().item()
            loss.backward()
        trainable=tuple(parameters(student).values())
        if any(w.grad is None or w.device!=device or w.grad.device!=device for w in trainable):
            raise RuntimeError("Missing native Bass recurrence or mask gradients on CUDA")
        size=torch.nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True)
        opt.step()
        if any(t.device!=device for s in opt.state.values() for t in s.values()):
            raise RuntimeError("A shared Bass Adam tensor left CUDA")
        reports[arm]=dict(supervised=direct_loss.item(),null=final_loss.item(),loss=loss.item(),gradient_norm=size.item(),
                         direct_bass=db.item(),direct_other=do.item(),cascade_bass=fb.item(),cascade_other=fo.item(),**diagnostic)
        del direct,actual,conditioned,direct_loss,db,do,final_loss,fb,fo,loss
    return dict(address=address,training_device=str(device),audio_sha256=audio_sha,arms=reports)


def deploy(peers,path,digest,arm):
    if arm not in RECIPE.arms or sha(path)!=digest:raise ValueError("Changed shared Bass checkpoint or arm")
    state=paired.validated_payload(torch.load(path,map_location="cpu",weights_only=True),recipe=RECIPE,learning_rate=LR)
    parents={k:checkpoint.state_sha256(m.state_dict()) for k,m in peers.items()}
    if (state["step"]!=STEPS or state["steps"]!=STEPS or state["parents"]!=parents or len(state["rng"]["cuda"])!=1
            or state["base_state_sha256"]!=checkpoint.state_sha256(peers.state_dict()) or any(v["training_device"]!="cuda:0" for v in state["history"])):
        raise ValueError("Incomplete shared Bass training or different base models")
    net=copy.deepcopy(peers).eval().requires_grad_(False)
    paired.apply_heads(net,state["arms"][arm]["parameters"],parameters=parameters)
    child=net["bass"].base;original=child.provenance["training_updates"]
    child.provenance.update(parent_training_updates=original,training_updates=original+STEPS,
                            shared_bass_cascade=dict(arm=arm,plan_sha256=state["plan_sha256"],checkpoint_sha256=digest))
    return net


def load_deployed(p,plan_sha,peers,path,digest,arm):
    if p["schema"]!=RECIPE.schema or sha(path)!=digest:raise ValueError("Changed native Bass plan or checkpoint")
    state=torch.load(path,map_location="cpu",weights_only=True)
    if (state["plan_sha256"]!=plan_sha or state["parents"]!=p["peers"] or [v["address"] for v in state["history"]]!=p["schedule"]):
        raise ValueError("The native Bass weights do not belong to this plan")
    return deploy(peers,path,digest,arm)


def main():
    from . import shared_bass_evaluation as evaluation
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("fit","replay","score","report","export"))
    for key in ("plan","output"):ap.add_argument("--"+key,required=True,type=Path)
    ap.add_argument("--sha256",required=True);ap.add_argument("--panel",choices=("development","transfer"))
    ap.add_argument("--arm",choices=RECIPE.arms);ap.add_argument("--onnx",type=Path)
    a=ap.parse_args();p=read(a.plan)
    if (sha(a.plan)!=a.sha256 or p["schema"]!=RECIPE.schema or p["fit_device"]!="cuda" or p["steps"]!=STEPS or p["lr"]!=LR
            or p["schedule"]!=read(p["addresses"]["path"])["schedule"] or len(p["schedule"])!=STEPS
            or (p["warmup_samples"],p["train_scored_samples"])!=(88064,32768) or (a.panel is not None)!=(a.stage=="score")
            or (a.arm is not None)!=(a.stage=="export") or (a.onnx is not None)!=(a.stage=="export")
            or any(sha(f)!=v for f,v in (p["source_bindings"]|p["input_bindings"]).items())):
        raise ValueError("Mismatched native Bass training recipe, stage or frozen inputs")
    allowed(p);a.output.mkdir(exist_ok=True,parents=True)
    if a.stage=="report":
        evaluation.report(p,a.sha256,a.output);return
    if a.stage=="export":
        from .conditioned_streaming_export import export_fp32
        end=read(a.output/"endpoint.json")
        peers=fader_null.peer_models(systems(p,"cpu"))
        net=load_deployed(p,a.sha256,peers,a.output/"paired.pt",end["checkpoint_sha256"],a.arm)
        meta=export_fp32(net,"second_pass",p["teacher_gain"],a.onnx,dict(arm=a.arm,plan_sha256=a.sha256,checkpoint_sha256=end["checkpoint_sha256"]))
        save(a.onnx.with_suffix(".json"),meta);return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"]:raise RuntimeError("The registered native training GPU is required")
    device=recovery.training_device(p);configure(p["seed"],device)
    if runtime(device)!=p["training_runtime"] or p["teacher_gain"]!=teacher_gain(p,device):
        raise RuntimeError("Changed native training runtime or cascade gain")
    children=systems(p,device)
    if a.stage=="score":evaluation.assess(p,a.sha256,a.output,children,a.panel)
    else:
        with record_lock(a.output/"fit.lock"):
            fader_training.fit(p,a.sha256,a.output,children,STEPS,replay=a.stage=="replay",protocol=sys.modules[__name__])


if __name__=="__main__":main()
