"""Fit donor-reference and downstream listening-target strengths on the GPU."""
import argparse
import os
from pathlib import Path

import numpy as np
import torch

from . import bass_protected_drums as model,checkpoint,conditioned_bass_confirmation as independent,data
from . import drum_conditioned_report as comparison,drum_conditioned_training as source,fader_null
from .bandwise_drum_blend import teacher_gain
from .joint_residual_training import check_track,read_audio
from .joint_teacher_training import configure,runtime
from .peer_readout_training import allowed,read,record_lock,save,sha
from .vocal_symmetry_training import systems


@torch.inference_mode()
def measure(peers,mix,truth,start,gain,device,strengths):
    b,d,v,gate,teacher,protected=model.material(peers,mix,device,gain)
    zero=lambda *size:torch.zeros(*size,device=device,dtype=torch.float64)
    mass=zero(len(mix));signal=zero(len(mix),4);moments=zero(len(mix),2)
    errors,closure,donor={}, {}, {}
    for arm,q in {"parent":0.,"teacher":0.,**strengths}.items():
        bass=b if arm=="parent" else model.estimate(peers["bass"],mix,b,d,gate,teacher,protected,q,gain,device)
        error=zero(len(mix),4);donation=zero(len(mix));peak=0.
        for left in range(start,mix.shape[-1],model.cascade.BLOCK):
            sl=slice(left,left+model.cascade.BLOCK)
            m,dr,bs,vo,pr=[x[...,sl].to(device) for x in (mix,d,bass,v,protected)]
            target=torch.stack([truth[k][...,sl].to(device) for k in fader_null.SOURCES],1).double()
            out=torch.stack((dr,bs,vo,m-((dr+bs)+vo)),1).double()
            error+=(out-target).square().sum((2,3));peak=max(peak,float((out.sum(1)-m).abs().max()))
            diff=(dr-q*pr).double()-target[:,0];donation+=diff.square().sum((1,2))
            if arm=="parent":
                signal+=target.square().sum((2,3));mass+=m.double().square().sum((1,2))
                moments+=torch.stack(((diff*pr.double()).sum((1,2)),pr.double().square().sum((1,2))),1)
        errors[arm]=error.tolist();donor[arm]=donation.tolist();closure[arm]=peak
        del bass
    if max(closure.values())>2e-6:raise ArithmeticError("Protected-donor Bass lost mixture closure")
    return [dict(frames=mix.shape[-1]-start,signal=signal[i].tolist(),mix_energy=float(mass[i]),closure=dict(closure),moments=moments[i].tolist(),
        errors={k:vals[i] for k,vals in errors.items()},donor_sse={k:vals[i] for k,vals in donor.items()}) for i in range(len(mix))]


def fit(p,digest,out,children,replay):
    peers=fader_null.peer_models(children);device=next(peers.parameters()).device
    if device.type!="cuda":raise RuntimeError("Calibrate both donor protection strengths on CUDA")
    gain=teacher_gain(p,device);grid={f"q{i}":v for i,v in enumerate(model.GRID)}
    obs=lambda values:torch.tensor(values,dtype=torch.float64,device=device)
    curve=obs([0.]*len(grid));linear=obs(0.);quadratic=obs(0.)
    folder=out/"artists";folder.mkdir(exist_ok=True);files={};seen=set()
    for i,item in enumerate(p["fit"]):
        allowed(p);f=folder/f"{i:03}.json";track=children[0][item["id"]];check_track(track,item)
        if not f.is_file():
            if replay:raise ValueError("Missing completed donor calibration record")
            rows=[]
            for j,point in enumerate(item["passages"]):
                allowed(p);guards=j in (0,len(item["passages"])-1)
                mix,truth=source.views(read_audio(track,point["offset"],p,seen),guards)
                vals=measure(peers,mix,truth,p["warmup_samples"],gain,device,grid)
                rows.extend(dict(kind=k,offset=point["offset"],**v) for k,v in zip(model.cascade.KINDS if guards else ("ordinary",),vals,strict=True))
            save(f,dict(item=item,plan_sha256=digest,device=str(device),rows=rows))
        doc=read(f)
        if doc["item"]!=item or doc["plan_sha256"]!=digest or doc["device"]!=str(device):raise ValueError("Mismatched calibration artist")
        for k,fraction in zip(model.cascade.KINDS,(.8,.1,.1),strict=True):
            rows=[v for v in doc["rows"] if v["kind"]==k]
            if len(rows)!=(8 if k=="ordinary" else 2):raise ValueError("Missing donor fit references")
            factor=fraction/len(p["fit"]);floor=(1e-4*obs([v["mix_energy"] for v in rows]).sum()).clamp_min(1e-12)
            err=obs([v["errors"]["teacher"] for v in rows]).sum(0).clamp_min(floor)
            xy,xx=obs([v["moments"] for v in rows]).sum(0)
            linear+=factor*xy/err[0];quadratic+=factor*xx/err[0]
            for j,arm in enumerate(grid):
                candidate=obs([v["errors"][arm] for v in rows]).sum(0)
                curve[j]+=factor*(.8*candidate[1]/err[1]+.2*candidate[3]/err[3])
        files[f.name]=sha(f);print("fit",i+1,item["artist"],flush=True)
    allowed(p)
    if not torch.isfinite(curve).all():raise ArithmeticError("Nonfinite downstream assessment")
    donor=model.cascade.limited_gain(-linear,quadratic)
    selected=obs(model.GRID)[torch.argmin(curve)]
    weights=dict(donor=donor.cpu(),downstream=selected.cpu());state=checkpoint.state_sha256(weights);path=out/"protection.pt"
    if replay or path.exists():
        old=torch.load(path,map_location="cpu",weights_only=True)
        if old["plan_sha256"]!=digest or old["state_sha256"]!=state or old["files"]!=files:raise ValueError("Donor protection recovery mismatch")
    else:
        checkpoint._atomic_save(path,dict(schema=model.SCHEMA,device=str(device),plan_sha256=digest,peers=p["peers"],teacher=p["teacher"],
            files=files,weights=weights,state_sha256=state))
    ep=out/"endpoint.json"
    end=dict(plan_sha256=digest,device=str(device),global_gain=gain,checkpoint_sha256=sha(path),state_sha256=state,files=files,
            weights={k:float(w) for k,w in weights.items()},cross=float(linear),power=float(quadratic),downstream_objective=curve.tolist())
    if replay:
        if read(ep)!=end:raise ArithmeticError("Replayed donor strengths changed")
        save(out/"recovery-verification.json",dict(plan_sha256=digest,endpoint_sha256=sha(ep),identical_coefficients=True,device=str(device)))
    else:save(ep,end)
    print("CUDA donor strengths",end["weights"],curve.tolist(),flush=True)


def assess(p,digest,out,children,label):
    net=fader_null.peer_models(children);device=next(net.parameters()).device;ep=out/"endpoint.json";end=read(ep)
    weights=model.load_weights(p,out/"protection.pt",end["checkpoint_sha256"],digest,device);gain=teacher_gain(p,device);strengths={k:float(v) for k,v in weights.items()}
    tracks=children[0]
    if label=="development":
        ref=p["valid"];manifest=data.load_manifest(ref["path"],expected_split="valid",expected_sha256=ref["sha256"],verify_audio_hashes=False)
        tracks={t.track_id:t for t in manifest.tracks}
    folder=out/label;folder.mkdir(exist_ok=True)
    for i,item in enumerate(p[label]):
        allowed(p);file=folder/f"{i:03}.json";identity=dict(item=item,plan_sha256=digest,endpoint_sha256=sha(ep),device=str(device))
        with record_lock(file.with_suffix(".lock")):
            if file.exists():
                if any(read(file)[k]!=v for k,v in identity.items()):raise ValueError("Changed saved song")
                continue
            track=tracks[item["id"]];check_track(track,item);media=source.recording(track)
            song,=measure(net,media["mixture"][None],{s:media[s][None] for s in fader_null.SOURCES},0,gain,device,strengths);guards=[]
            for at in (item["offsets"][0],item["offsets"][-1]):
                allowed(p);n=p["warmup_samples"]+p["scored_samples"];local={k:v[...,at:at+n] for k,v in media.items()}
                views,truth=source.views(local,True);solo,absent=measure(net,views[1:],{s:v[1:] for s,v in truth.items()},p["warmup_samples"],gain,device,strengths)
                guards.append(dict(offset=at,solo=solo,absent=absent))
            save(file,identity|dict(song=song,guards=guards,media_sha256={k:track.files[k].sha256 for k in media}))
            del media,local,views,truth
        print(label,i+1,item["artist"],flush=True)


def report(p,digest,out):
    ep=out/"endpoint.json";e=read(ep);panels,intervals,coverage,files={},{},{},{}
    if e["plan_sha256"]!=digest or e["checkpoint_sha256"]!=sha(out/"protection.pt"):raise ValueError("Changed protected-donor endpoint")
    pairs=tuple((a,b) for a in model.ARMS for b in ("parent","teacher"))+(("downstream","donor"),("teacher","parent"))
    for label in ("development","transfer"):
        docs=[]
        for i,item in enumerate(p[label]):
            f=out/label/f"{i:03}.json";v=read(f)
            if v["item"]!=item or v["device"]!="cuda:0" or v["plan_sha256"]!=digest or v["endpoint_sha256"]!=sha(ep):raise ValueError("Missing paired original recording")
            files[label+"/"+f.name]=sha(f);docs.append(v)
        panels[label]=comparison.cohort(docs,p["seed"],comparisons=pairs);intervals[label]={}
        roots=sorted({v["item"]["root"] for v in docs})
        for arm in model.ARMS:
            vals={r:[] for r in roots};donors={r:[] for r in roots}
            for doc in docs:
                root=doc["item"]["root"];gain=comparison.per_artist(doc,arm,"teacher")["bass"]
                if gain is not None:vals[root].append(gain)
                whole=doc["song"]
                if whole["signal"][0]>2e-5*whole["frames"]:
                    error=whole["donor_sse"];donors[root].append(10*np.log10(max(error["teacher"],1e-24)/max(error[arm],1e-24)))
            intervals[label][arm]=dict(bass=independent.summarize(vals,p["seed"]),donor_drums=independent.summarize(donors,p["seed"]))
        coverage[label]=dict(songs=len(docs),frames=sum(v["song"]["frames"] for v in docs))
    criteria={}
    for arm in model.ARMS:
        t=panels["transfer"][arm+"_vs_teacher"];parent=panels["transfer"][arm+"_vs_parent"]["bass"];dev=panels["development"][arm+"_vs_teacher"]["bass"]["mean"]
        def ge(k,x):return t[k]["mean"] is not None and t[k]["mean"]>=x
        criteria[arm]=dict(bass=ge("bass",.04) and intervals["transfer"][arm]["bass"]["ci975"][0]>0,other=ge("other",-.02),four=ge("four_stems",0),
            solo=ge("solo",-.05),absent=ge("absent",-.05),development=dev is not None and dev>=0,parent_bass=parent["mean"]>=.10 and parent["ci95"][0]>0)
    passed={a:all(v.values()) for a,v in criteria.items()};lower=panels["transfer"]["downstream_vs_donor"]["bass"]["ci95"][0]
    save(out/"result.json",dict(plan_sha256=digest,endpoint_sha256=sha(ep),files=files,panels=panels,intervals=intervals,coverage=coverage,
            criteria=criteria,qualified_arms=passed,qualifies=any(passed.values()),downstream_benefit=lower is not None and lower>0,fit_device=e["device"]))
    print("Protected subtraction",passed,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("stage",choices=("fit","replay","score","report"));cli.add_argument("--panel",choices=("development","transfer"))
    cli.add_argument("--plan",required=True,type=Path);cli.add_argument("--sha256",required=True);cli.add_argument("--output",required=True,type=Path)
    a=cli.parse_args();p=read(a.plan)
    if sha(a.plan)!=a.sha256 or p["schema"]!=model.SCHEMA or (a.stage=="score")!=(a.panel is not None) or any(
        sha(f)!=v for f,v in (p["source_bindings"]|p["input_bindings"]).items()):raise ValueError("Changed blend plan, source or inputs")
    allowed(p);a.output.mkdir(parents=True,exist_ok=True)
    if a.stage=="report":report(p,a.sha256,a.output);return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError("Registered training GPU unavailable")
    configure(p["seed"],"cuda")
    if runtime("cuda")!=p["training_runtime"]:raise ValueError("Changed CUDA runtime")
    children=systems(p,"cuda")
    if a.stage=="score":assess(p,a.sha256,a.output,children,a.panel)
    else:
        with record_lock(a.output/"fit.lock"):fit(p,a.sha256,a.output,children,a.stage=="replay")


if __name__=="__main__":main()
