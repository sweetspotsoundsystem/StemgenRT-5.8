"""Fit and assess Bass re-separation after predicted or diagnostic reference drum removal."""
import argparse
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from . import checkpoint, data, drum_conditioned_bass as method, fader_null
from .joint_residual_training import check_track, read_audio
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, record_lock, save, sha
from .vocal_symmetry_training import systems

SOURCES=fader_null.SOURCES
ROLES=("parent",*method.ARMS)


def views(media,guards):
    m=media["mixture"];d,b,v,o=(media[s] for s in SOURCES)
    mixture=[m];truth={s:[media[s]] for s in SOURCES}
    if guards:
        mixture.extend((b,m-b))
        for s,x in zip(SOURCES,(d,b,v,o),strict=True):
            truth[s].extend((x if s=="bass" else torch.zeros_like(x),torch.zeros_like(x) if s=="bass" else x))
    return torch.stack(mixture),{s:torch.stack(v) for s,v in truth.items()}


@torch.inference_mode()
def score_material(peers,mixture,refs,device,start,weights=None):
    signals=method.outputs(peers,mixture,device,refs["drums"])
    return score_directions(signals,mixture,refs,device,start,weights)


def score_directions(signals,mixture,refs,device,start,weights=None):
    """Accumulate physical stem errors and fitting moments for supplied Bass waveform changes."""
    bass,drums,vocals,direction=signals
    n=mixture.shape[0]
    zeros=lambda *shape:torch.zeros(*shape,device=device,dtype=torch.float64)
    signal=zeros(n,4);mix_power=zeros(n);errors={"parent":zeros(n,4)}
    moments={k:zeros(n,3) for k in direction}
    if weights is not None:errors.update({k:zeros(n,4) for k in direction})
    closures={k:0. for k in errors}
    for left in range(start,mixture.shape[-1],method.BLOCK):
        region=slice(left,left+method.BLOCK)
        m,b,d,v=[x[...,region].to(device) for x in (mixture,bass,drums,vocals)]
        target=torch.stack([refs[s][...,region].to(device) for s in SOURCES],1).double()
        signal+=target.square().sum((2,3));mix_power+=m.double().square().sum((1,2))
        other=m-((d+b)+v)
        parent=torch.stack((d,b,v,other),1).double()
        err=parent-target
        errors["parent"]+=err.square().sum((2,3))
        closures["parent"]=max(closures["parent"],float((parent.sum(1)-m).abs().max()))
        for name,delta in direction.items():
            shift=delta[...,region].to(device)
            dd=shift.double()
            moments[name]+=torch.stack((dd.square().sum((1,2)),(err[:,1]*dd).sum((1,2)),(err[:,3]*dd).sum((1,2))),1)
            if weights is not None:
                pred=b+weights[name].float()*shift
                complement=m-((d+pred)+v)
                observed=torch.stack((d,pred,v,complement),1).double()
                errors[name]+=(observed-target).square().sum((2,3))
                closures[name]=max(closures[name],float((observed.sum(1)-m).abs().max()))
    if max(closures.values())>2e-6:raise ArithmeticError("Conditioned Bass or residual Other is not physically aligned")
    result=[]
    for i in range(n):
        result.append(dict(frames=mixture.shape[-1]-start,signal=signal[i].tolist(),mix_energy=float(mix_power[i]),
            errors={k:v[i].tolist() for k,v in errors.items()},moments={k:v[i].tolist() for k,v in moments.items()},closure=closures))
    return result


def fit(plan,digest,out,children,*,arms=method.ARMS,measurement=score_material,schema="drum-conditioned-bass-v1",replay=False):
    device=next(children[3].parameters()).device
    if device.type!="cuda":raise RuntimeError("The calibration and all learned coefficients require CUDA")
    net=fader_null.peer_models(children);folder=out/"fit";folder.mkdir(exist_ok=True);seen=set();files={};artists=[]
    for i,item in enumerate(plan["fit"]):
        allowed(plan);f=folder/f"{i:03}.json";track=children[0][item["id"]];check_track(track,item)
        if not f.exists():
            if replay:raise ValueError("Cannot replay missing fitting artist")
            rows=[]
            for j,point in enumerate(item["passages"]):
                allowed(plan);at=point["offset"];media=read_audio(track,at,plan,seen)
                guards=j in (0,len(item["passages"])-1)
                mixture,truth=views(media,guards)
                stats=measurement(net,mixture,truth,device,plan["warmup_samples"])
                rows.extend(dict(kind=k,offset=at,**v) for k,v in zip(method.KINDS if guards else ("ordinary",),stats,strict=True))
            save(f,dict(plan_sha256=digest,item=item,rows=rows,device=str(device)))
        doc=read(f)
        if doc["item"]!=item or doc["plan_sha256"]!=digest or doc["device"]!="cuda:0" or len(doc["rows"])!=12:
            raise ValueError("Invalid completed fitting-artist statistics")
        artists.append(doc);files[f.name]=sha(f)
        print("fit artist",i+1,item["artist"],flush=True)
    with record_lock(out/"fit.lock"):
        allowed(plan)
        lin=torch.zeros(len(arms),device=device,dtype=torch.float64);quad=torch.zeros_like(lin)
        for artist in artists:
            for kind,weight in zip(method.KINDS,(.8,.1,.1),strict=True):
                rows=[v for v in artist["rows"] if v["kind"]==kind]
                make=lambda values: torch.tensor(values,device=device,dtype=torch.float64)
                base=make([v["errors"]["parent"] for v in rows]).sum(0)
                floor=(1e-4*make([v["mix_energy"] for v in rows]).sum()).clamp_min(1e-12)
                eb=base[1].maximum(floor);eo=base[3].maximum(floor)
                for j,k in enumerate(arms):
                    sec,db,do=make([v["moments"][k] for v in rows]).sum(0)
                    lin[j]+=weight*(.8*db/eb-.2*do/eo)/len(artists)
                    quad[j]+=weight*sec*(.8/eb+.2/eo)/len(artists)
        coeff=method.limited_gain(lin,quad)
        weights={k:coeff[j].detach().cpu() for j,k in enumerate(arms)}
        state=checkpoint.state_sha256(weights)
        doc=dict(schema=schema,training_device=str(device),plan_sha256=digest,parents=plan["peers"],
                 training_runtime=plan["training_runtime"],fit_artists=[r["item"]["artist"] for r in artists],
                 statistics=files,weights=weights,state_sha256=state)
        dest=out/"calibration.pt"
        if replay and (not dest.is_file() or not (out/"endpoint.json").is_file()):raise ValueError("No completed calibration to replay")
        if dest.exists():
            prior=torch.load(dest,map_location="cpu",weights_only=True)
            if prior["state_sha256"]!=state or prior["statistics"]!=files or prior["plan_sha256"]!=digest:
                raise ValueError("Recovery did not reproduce the fitted state")
        else:checkpoint._atomic_save(dest,doc)
        endpoint=dict(plan_sha256=digest,checkpoint_sha256=sha(dest),state_sha256=state,device=str(device),fit_artists=len(artists),
                      files=files,weights={k:float(x) for k,x in weights.items()},linear=lin.tolist(),quadratic=quad.tolist())
        if (out/"endpoint.json").is_file() and read(out/"endpoint.json")!=endpoint:raise ArithmeticError("Changed recovered endpoint")
        if replay:
            save(out/"recovery-verification.json",dict(plan_sha256=digest,device=str(device),endpoint_sha256=sha(out/"endpoint.json"),identical_coefficients=True))
        else:
            save(out/"endpoint.json",endpoint)
        print("CUDA blend",endpoint["weights"],flush=True)


def recording(track):
    media={}
    for k in ("mixture",*SOURCES):
        entry=track.files[k]
        if sha(entry.path)!=entry.sha256:raise ValueError("Registered original audio bytes differ")
        with sf.SoundFile(entry.path) as h:
            if h.channels!=2 or h.samplerate!=44100 or len(h)<track.effective_frames:raise ValueError("Wrong full-song recording geometry")
            media[k]=torch.from_numpy(np.ascontiguousarray(h.read(track.effective_frames,dtype="float32",always_2d=True).T))
    return media


def assess(plan,digest,out,children,label):
    net=fader_null.peer_models(children);device=next(net.parameters()).device;tracks=children[0]
    endpoint=out/"endpoint.json";end=read(endpoint)
    if end["plan_sha256"]!=digest or end["device"]!="cuda:0":raise ValueError("Held artists require the completed CUDA calibration")
    weights=method.calibrated(plan,out/"calibration.pt",end["checkpoint_sha256"],device,plan_sha256=digest)
    if label=="development":
        v=plan["valid"];manifest=data.load_manifest(v["path"],expected_split="valid",expected_sha256=v["sha256"],verify_audio_hashes=False)
        tracks={t.track_id:t for t in manifest.tracks}
    folder=out/label;folder.mkdir(exist_ok=True)
    for i,item in enumerate(plan[label]):
        allowed(plan);f=folder/f"{i:03}.json";track=tracks[item["id"]];check_track(track,item)
        with record_lock(f.with_suffix(".lock")):
            ident=dict(item=item,plan_sha256=digest,endpoint_sha256=sha(endpoint),device=str(device))
            if f.exists():
                if any(read(f)[k]!=v for k,v in ident.items()):raise ValueError("Changed full-song score")
                continue
            media=recording(track);raw={s:media[s][None] for s in SOURCES}
            whole,=score_material(net,media["mixture"][None],raw,device,0,weights)
            guards=[]
            for at in (item["offsets"][0],item["offsets"][-1]):
                allowed(plan)
                n=plan["warmup_samples"]+plan["scored_samples"]
                clips={s:t[...,at:at+n] for s,t in media.items()}
                m,truth=views(clips,True)
                vals=score_material(net,m[1:],{s:t[1:] for s,t in truth.items()},device,plan["warmup_samples"],weights)
                guards.append(dict(offset=at,solo=vals[0],absent=vals[1]))
            save(f,ident|dict(song=whole,guards=guards,media_sha256={k:track.files[k].sha256 for k in media}))
            del media,raw
        print(label,i+1,item["artist"],whole["frames"],flush=True)


def main():
    from . import drum_conditioned_report
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("fit","replay","score","report"));cli.add_argument("--panel",choices=("transfer","development"))
    cli.add_argument("--plan",type=Path,required=True);cli.add_argument("--sha256",required=True);cli.add_argument("--output",type=Path,required=True)
    a=cli.parse_args();p=read(a.plan)
    if (sha(a.plan)!=a.sha256 or p["schema"]!="drum-conditioned-bass-v1" or (a.stage=="score")!=(a.panel is not None) or
            any(sha(f)!=v for f,v in (p["source_bindings"]|p["input_bindings"]).items())):
        raise ValueError("Conditioning study identity or arguments changed")
    allowed(p);a.output.mkdir(exist_ok=True,parents=True)
    if a.stage=="report":
        drum_conditioned_report.report(p,a.sha256,a.output);return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("Registered CUDA device unavailable")
    configure(p["seed"],"cuda")
    if runtime("cuda")!=p["training_runtime"]:raise ValueError("The CUDA runtime changed")
    children=systems(p,"cuda")
    if a.stage=="score":assess(p,a.sha256,a.output,children,a.panel)
    else:
        if a.stage=="replay":
            if not (a.output/"endpoint.json").is_file():raise ValueError("Replay requires a completed calibration")
            e=sha(a.output/"endpoint.json")
        fit(p,a.sha256,a.output,children)
        if a.stage=="replay":
            if sha(a.output/"endpoint.json")!=e:raise ArithmeticError("CUDA reconstruction changed calibration")
            save(a.output/"recovery-verification.json",dict(plan_sha256=a.sha256,endpoint_sha256=e,identical_coefficients=True,device="cuda:0"))

if __name__=="__main__":main()
