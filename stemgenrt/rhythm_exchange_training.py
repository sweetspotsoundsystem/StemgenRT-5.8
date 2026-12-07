"""Fit, recover, and assess the causal Drums/Bass exchange on registered artists."""
import argparse
import os
from pathlib import Path

import torch

from . import bass_vocal_training as recovery, checkpoint, fader_null, rhythm_exchange as model
from . import instrument_vocal_training as scoring, stereo_wiener as stems, stereo_wiener_training as study
from .bandwise_drum_blend import teacher_gain
from .bounded_readout_training import fit_or_replay
from .context_readout_training import signatures
from .joint_residual_training import check_track, read_audio
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, record_lock, save, sha
from .rhythm_exchange_schedule import GUARDS
from .vocal_symmetry_training import systems


def views(media,bass_gain,guard):
    if bass_gain not in (.5,1.5) or guard not in GUARDS:
        raise ValueError("Unknown rhythm training intervention")
    mix,drums,bass=(media[k] for k in ("mixture","drums","bass"))
    solo=guard.endswith("_solo")
    is_drum=guard.startswith("drums")
    source=drums if is_drum else bass
    waves=torch.stack((mix,mix+(bass_gain-1)*bass,source if solo else mix-source))
    scale=(.95/waves.abs().amax().clamp_min(1e-12)).clamp_max(1.)
    td=torch.stack((drums,drums,drums if is_drum==solo else torch.zeros_like(drums)))
    tb=torch.stack((bass,bass_gain*bass,bass if is_drum!=solo else torch.zeros_like(bass)))
    return tuple(x*scale for x in (waves,td,tb))


def students(device):
    if device.type!="cuda" or not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("Rhythm exchange updates require the registered CUDA GPU")
    heads={arm:model.RhythmExchange(arm).to(device) for arm in model.RECIPE.arms}
    optimizers={a:torch.optim.Adam(h.parameters(),lr=model.LR,foreach=False,capturable=True) for a,h in heads.items()}
    return heads,optimizers


def step(p,children,pair,heads,optimizers,items,address,seen):
    allowed(p)
    device=next(pair.parameters()).device
    if device.type!="cuda" or p["fit_device"]!="cuda" or os.environ["CUDA_VISIBLE_DEVICES"]!=p["gpu_uuid"]:
        raise RuntimeError("The registered CUDA rhythm training device is required")
    track=children[0][address["id"]]
    check_track(track,items[address["id"]])
    crop=p|{"scored_samples":p["train_scored_samples"]}
    media=read_audio(track,address["offset"],crop,seen)
    waves,drum_ref,bass_ref=views(media,address["bass_gain"],address["guard"])
    identity=checkpoint.state_sha256({"wave":waves,"drums":drum_ref,"bass":bass_ref})
    warm=p["warmup_samples"];context=model.HISTORY+model.PAST*model.HOP
    with torch.no_grad():
        _,d,b,_=model.base_sources(fader_null.peer_models(children),waves,device,p["teacher_gain"])
        field,cues,_=model.spectra(d[...,warm-context:].to(device),b[...,warm-context:].to(device))
        mix,d,b,td,tb=(x[...,warm:].to(device) for x in (waves,d,b,drum_ref,bass_ref))
        power=lambda x:x.double().square().mean((-2,-1))
        floor=(.001*power(mix)).clamp_min(1e-10)
        sd=power(d.double()-td).maximum(floor);sb=power(b.double()-tb).maximum(floor)
        fractions=floor.new_tensor([.65,.20,.15])
        def objective(left,right):
            drums=(power(left.double()-td)/sd).dot(fractions)
            bass=(power(right.double()-tb)/sb).dot(fractions)
            return .5*(drums+bass),drums,bass
        optimum=((d.double()-td)*sb[:,None,None]+(tb.double()-b)*sd[:,None,None])/(sd+sb)[:,None,None]
        oracle,*_=objective(*model.transfer(mix,d,b,optimum.float()))
        original,*_=objective(d,b)
    reports={}
    for arm,head in heads.items():
        opt=optimizers[arm]
        opt.zero_grad(set_to_none=True)
        delta=head(field,cues)[...,context:]
        left,right=model.transfer(mix,d,b,delta)
        loss,dl,bl=objective(left,right)
        if loss.device!=device or not torch.isfinite(loss):
            raise ArithmeticError("Invalid rhythm exchange CUDA objective")
        loss.backward()
        values=tuple(head.parameters())
        if any(v.grad is None or v.grad.device!=device for v in values):
            raise RuntimeError("Rhythm gradient is missing or on another device")
        norm=torch.nn.utils.clip_grad_norm_(values,1.,error_if_nonfinite=True)
        opt.step()
        if any(v.device!=device for state in opt.state.values() for v in state.values()):
            raise RuntimeError("Rhythm Adam state left the registered CUDA device")
        reports[arm]=dict(loss=loss.item(),drums=dl.item(),bass=bl.item(),gradient_norm=norm.item())
    return dict(address=address,training_device=str(device),audio_sha256=identity,teacher_loss=original.item(),
                bounded_reference_exchange=oracle.item(),arms=reports)


@torch.inference_mode()
def measure(peers,mix,truth,start,bass_gain,device,heads):
    n=len(mix)
    first,drums,bass,vocal=model.base_sources(peers,mix,device,bass_gain)
    zeros=lambda *dims:torch.zeros(*dims,dtype=torch.float64,device=device)
    mass=zeros(n);signal=zeros(n,4)
    errors={a:zeros(n,4) for a in ("parent","teacher",*heads)}
    closure={a:zeros(n) for a in errors}
    budgets={a:zeros(n,3,2) for a in heads}
    residual_change={a:zeros(n) for a in heads}
    for at,d,b,field,cues in model.windows(drums,bass,device):
        right=at+d.shape[-1];sl=slice(at,right)
        m,v=mix[...,sl].to(device),vocal[...,sl].to(device)
        base=torch.stack((d,b,v),1)
        outputs={"parent":stems.complete(m,torch.stack((d,first[...,sl].to(device),v),1)),"teacher":stems.complete(m,base)}
        for a,head in heads.items():
            left,new_b=model.transfer(m,d,b,head(field,cues)[...,:d.shape[-1]])
            triple=torch.stack((left,new_b,v),1)
            budgets[a]=torch.maximum(budgets[a],stems.certify(m,base,triple))
            outputs[a]=stems.complete(m,triple)
            residual_change[a]=torch.maximum(residual_change[a],(outputs[a][:,3]-outputs["teacher"][:,3]).abs().amax((1,2)))
        if right<=start:
            continue
        off=max(0,start-at)
        expected=torch.stack([truth[k][...,at+off:right].to(device) for k in fader_null.SOURCES],1).double()
        signal+=expected.square().sum((2,3));mass+=m[...,off:].double().square().sum((1,2))
        for a,wave in outputs.items():
            scored=wave[...,off:].double()
            errors[a]+=(scored-expected).square().sum((2,3))
            closure[a]=torch.maximum(closure[a],(scored.sum(1)-m[...,off:]).abs().amax((1,2)))
    if (any(not v.isfinite().all() for v in errors.values()) or any(v.max()>2e-6 for v in (*closure.values(),*residual_change.values()))
            or any(not torch.equal(errors[a][:,2],errors["teacher"][:,2]) for a in heads)):
        raise ArithmeticError("Rhythm exchange changed Vocals, the rest of the mixture, or the physical sum")
    return [dict(frames=mix.shape[-1]-start,mix_energy=mass[i].item(),signal=signal[i].tolist(),
                 errors={k:v[i].tolist() for k,v in errors.items()},closure={k:v[i].item() for k,v in closure.items()},
                 bounds={k:v[i].tolist() for k,v in budgets.items()},other_roundoff={k:v[i].item() for k,v in residual_change.items()},
                 verified_hops=(mix.shape[-1]+model.HOP-1)//model.HOP) for i in range(n)]


def assess(p,digest,out,children,label):
    peers=fader_null.peer_models(children)
    device=next(peers.parameters()).device
    h=read(out/"endpoint.json")["checkpoint_sha256"]
    heads={a:model.load_head(p,digest,out/"paired.pt",h,a,device) for a in model.RECIPE.arms}
    scoring.score_panel(p,digest,out,children,label,device,
        lambda m,r,s:measure(peers,m,r,s,p["teacher_gain"],device,heads),interventions=study.views,kinds=study.KINDS)


def report(p,digest,out):
    e=out/"endpoint.json";end=read(e)
    if end["plan_sha256"]!=digest or sha(out/"paired.pt")!=end["checkpoint_sha256"]:
        raise ValueError("Changed rhythm exchange endpoint")
    arms=model.RECIPE.arms
    pairs=[(a,b) for a in arms for b in ("parent","teacher")]+[("context","band"),("teacher","parent")]
    panels,files,coverage,certs=study.summarize_results(p,digest,out,arms,pairs)
    criteria={}
    for a in arms:
        tab=panels["transfer"][a+"_vs_teacher"]
        ge=lambda k,v:tab[k]["mean"] is not None and tab[k]["mean"]>=v
        dev=panels["development"][a+"_vs_teacher"]["four_stems"]["mean"]
        criteria[a]=dict(four=ge("four_stems",.035) and tab["four_stems"]["ci975"][0]>0,
                         both=all(ge(k,.035) for k in ("bass","drums")),one=any(ge(k,.090) for k in ("bass","drums")),
                         interventions=all(ge(k,-.05) for k in study.KINDS[1:]),development=dev is not None and dev>=0,
                         physical_bounds=True,vocals_and_other_preserved=True)
    passed={k:all(v.values()) for k,v in criteria.items()}
    save(out/"result.json",dict(plan_sha256=digest,endpoint_sha256=sha(e),fit_device="cuda:0",files=files,panels=panels,coverage=coverage,
                               certificates=certs,criteria=criteria,qualified_arms=passed,qualifies=any(passed.values())))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("fit","replay","score","report"))
    ap.add_argument("--panel",choices=("development","transfer"))
    ap.add_argument("--plan",type=Path,required=True)
    ap.add_argument("--sha256",required=True)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args();p=read(a.plan)
    if (sha(a.plan)!=a.sha256 or p["schema"]!=model.RECIPE.schema or p["fit_device"]!="cuda" or p["steps"]!=model.STEPS
            or p["lr"]!=model.LR or len(p["schedule"])!=model.STEPS or p["schedule"]!=read(p["addresses"]["path"])["schedule"]
            or (p["warmup_samples"],p["train_scored_samples"])!=(88064,32768) or (a.stage=="score")!=(a.panel is not None)
            or any(sha(f)!=v for f,v in (p["source_bindings"]|p["input_bindings"]).items())):
        raise ValueError("Changed rhythm exchange training plan, files, or stage")
    allowed(p);a.output.mkdir(exist_ok=True,parents=True)
    if a.stage=="report":
        report(p,a.sha256,a.output);return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"]:
        raise RuntimeError("The registered CUDA GPU is required")
    device=recovery.training_device(p);configure(p["seed"],device)
    if runtime(device)!=p["training_runtime"] or teacher_gain(p,device)!=p["teacher_gain"]:
        raise RuntimeError("The registered runtime or frozen separator changed")
    children=systems(p,device)
    if a.stage=="score":
        assess(p,a.sha256,a.output,children,a.panel)
    else:
        with record_lock(a.output/"fit.lock"):
            fit_or_replay(p,a.sha256,a.output,children,a.stage,model.STEPS,method=model,make_students=students,take_step=step,state_signatures=signatures)


if __name__=="__main__":
    main()
