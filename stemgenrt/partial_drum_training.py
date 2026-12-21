"""Select partial drum suppression on CUDA and compare it with the parent and two-pass teacher."""
import argparse
import os
from pathlib import Path

import torch

from . import checkpoint, data, fader_null, partial_drum_input as model
from . import drum_conditioned_bass as cascade, drum_conditioned_report as comparison
from . import drum_conditioned_training as prior
from .joint_residual_training import check_track, read_audio
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, record_lock, save, sha
from .vocal_symmetry_training import systems

SOURCES=fader_null.SOURCES
GRID_NAMES=tuple("gain"+str(round(100*g)) for g in model.GAINS)


@torch.inference_mode()
def measurements(net,mix,truth,start,device,gains,teacher=None):
    if teacher is None:
        dr=cascade.stream(net["drums"],mix,device);vo=cascade.stream(net["vocals"],mix,device)
        values={}
    else:
        base,dr,vo,vectors=cascade.outputs(net,mix,device)
        values={"parent":base,"teacher":base+teacher*vectors["second_pass"]}
        del vectors
    gate=cascade.activity(mix,dr,device)
    for key,gain in gains.items():
        values[key]=cascade.stream(net["bass"],model.reduced_input(mix,dr,gate,gain),device)
    n=len(mix);signal=torch.zeros(n,4,device=device,dtype=torch.float64);power=signal[:,0].clone()
    errors={k:torch.zeros_like(signal) for k in values};closure={k:0. for k in values}
    for left in range(start,mix.shape[-1],cascade.BLOCK):
        sl=slice(left,left+cascade.BLOCK);m=mix[...,sl].to(device);d=dr[...,sl].to(device);v=vo[...,sl].to(device)
        ref=torch.stack([truth[k][...,sl].to(device) for k in SOURCES],1).double()
        signal+=ref.square().sum((2,3));power+=m.double().square().sum((1,2))
        for key,wave in values.items():
            b=wave[...,sl].to(device);other=m-((d+b)+v)
            pred=torch.stack((d,b,v,other),1).double()
            errors[key]+=(pred-ref).square().sum((2,3));closure[key]=max(closure[key],float((pred.sum(1)-m).abs().max()))
    if max(closure.values())>2e-6:raise ArithmeticError("Input-conditioned stems lost mixture closure")
    return [dict(frames=mix.shape[-1]-start,signal=signal[i].tolist(),mix_energy=float(power[i]),
        errors={k:v[i].tolist() for k,v in errors.items()},closure=closure) for i in range(n)]


def fit(p,digest,out,children,replay):
    net=fader_null.peer_models(children);device=next(net.parameters()).device
    if device.type!="cuda":raise RuntimeError("Calibration requires its registered GPU")
    folder=out/"fit";folder.mkdir(exist_ok=True);files={};seen=set()
    objective=torch.zeros(len(model.GAINS),dtype=torch.float64,device=device)
    for i,item in enumerate(p["fit"]):
        allowed(p);f=folder/f"{i:03}.json";track=children[0][item["id"]];check_track(track,item)
        if not f.is_file():
            if replay:raise ValueError("Missing calibrated training artist")
            examples=[]
            for j,passage in enumerate(item["passages"]):
                allowed(p);at=passage["offset"]
                media=read_audio(track,at,p,seen);mix,truth=prior.views(media,j in (0,len(item["passages"])-1))
                rows=measurements(net,mix,truth,p["warmup_samples"],device,dict(zip(GRID_NAMES,model.GAINS,strict=True)))
                examples.extend(row|dict(offset=at,kind=kind) for row,kind in zip(rows,("ordinary","solo","absent")))
            save(f,dict(plan_sha256=digest,item=item,rows=examples,device=str(device)))
        row=read(f)
        if row["item"]!=item or row["plan_sha256"]!=digest or row["device"]!=str(device):raise ValueError("Wrong fit record")
        for kind,weight,count in (("ordinary",.8,8),("solo",.1,2),("absent",.1,2)):
            samples=[v for v in row["rows"] if v["kind"]==kind]
            if len(samples)!=count:raise ValueError("Incomplete recording balance")
            by=torch.tensor([[v["errors"][k] for k in GRID_NAMES] for v in samples],device=device,dtype=torch.float64).sum(0)
            limit=max(1e-12,1e-4*sum(v["mix_energy"] for v in samples))
            objective+=weight*(.8*by[:,1]/by[0,1].clamp_min(limit)+.2*by[:,3]/by[0,3].clamp_min(limit))/len(p["fit"])
        files[f.name]=sha(f);print("fit",i+1,item["artist"],flush=True)
    allowed(p);index=model.select(objective)
    train=dict(index=torch.tensor(index,dtype=torch.int64),objective=objective.cpu())
    state=checkpoint.state_sha256(train);path=out/"input.pt"
    if path.is_file() or replay:
        existing=torch.load(path,map_location="cpu",weights_only=True)
        if existing["state_sha256"]!=state or existing["files"]!=files or existing["plan_sha256"]!=digest:raise ValueError("CUDA recovery differs")
    else:
        checkpoint._atomic_save(path,dict(schema=p["schema"],plan_sha256=digest,parents=p["peers"],runtime=p["training_runtime"],grid=model.GAINS,
            device=str(device),files=files,calibration=train,state_sha256=state))
    end=dict(plan_sha256=digest,checkpoint_sha256=sha(path),state_sha256=state,files=files,device=str(device),gain=model.GAINS[index],objective=objective.tolist())
    if replay:
        if read(out/"endpoint.json")!=end:raise ArithmeticError("Recovered endpoint differs")
        save(out/"recovery-verification.json",dict(endpoint_sha256=sha(out/"endpoint.json"),plan_sha256=digest,identical_coefficients=True,device=str(device)))
    else:save(out/"endpoint.json",end)
    print("Input suppression",model.GAINS[index],end["objective"],flush=True)


def assess(p,digest,out,children,label):
    net=fader_null.peer_models(children);device=next(net.parameters()).device
    path=out/"endpoint.json";end=read(path);gain=model.load_gain(p,out/"input.pt",end["checkpoint_sha256"],digest)
    t=p["teacher"];old=read(t["plan_path"])
    teacher=float(cascade.calibrated(old,t["checkpoint_path"],t["checkpoint_sha256"],device,plan_sha256=t["plan_sha256"])["second_pass"])
    tracks=children[0]
    if label=="development":
        v=p["valid"];catalogue=data.load_manifest(v["path"],expected_split="valid",expected_sha256=v["sha256"],verify_audio_hashes=False)
        tracks={x.track_id:x for x in catalogue.tracks}
    folder=out/label;folder.mkdir(exist_ok=True)
    for i,item in enumerate(p[label]):
        allowed(p);f=folder/f"{i:03}.json";identity=dict(plan_sha256=digest,item=item,device=str(device),endpoint_sha256=sha(path))
        with record_lock(f.with_suffix(".lock")):
            if f.is_file():
                if any(read(f)[k]!=v for k,v in identity.items()):raise ValueError("Wrong saved artist")
                continue
            track=tracks[item["id"]];check_track(track,item);media=prior.recording(track)
            song,=measurements(net,media["mixture"][None],{s:media[s][None] for s in SOURCES},0,device,{"input":gain},teacher)
            guards=[]
            for at in (item["offsets"][0],item["offsets"][-1]):
                allowed(p);n=p["warmup_samples"]+p["scored_samples"];local={k:v[...,at:at+n] for k,v in media.items()}
                mix,truth=prior.views(local,True)
                solo,absent=measurements(net,mix[1:],{s:v[1:] for s,v in truth.items()},p["warmup_samples"],device,{"input":gain},teacher)
                guards.append(dict(offset=at,solo=solo,absent=absent))
            save(f,identity|dict(song=song,guards=guards,media_sha256={k:track.files[k].sha256 for k in media}))
            del media,mix,truth,local
        print(label,i+1,item["artist"],flush=True)


def report(p,digest,out):
    panels={};files={};coverage={};end=read(out/"endpoint.json")
    if end["plan_sha256"]!=digest or sha(out/"input.pt")!=end["checkpoint_sha256"]:raise ValueError("Changed input checkpoint")
    for label in ("development","transfer"):
        docs=[]
        for i,item in enumerate(p[label]):
            f=out/label/f"{i:03}.json";r=read(f)
            if r["plan_sha256"]!=digest or r["item"]!=item or r["device"]!="cuda:0" or r["endpoint_sha256"]!=sha(out/"endpoint.json"):raise ValueError("Incomplete assessment")
            docs.append(r);files[label+"/"+f.name]=sha(f)
        panels[label]=comparison.cohort(docs,p["seed"],comparisons=(("input","parent"),("input","teacher"),("teacher","parent")))
        coverage[label]=dict(songs=len(docs),frames=sum(r["song"]["frames"] for r in docs))
    tab=panels["transfer"]["input_vs_parent"]
    ge=lambda record,minimum:record["mean"] is not None and record["mean"]>=minimum
    bass=tab["bass"]
    checks=dict(bass=ge(bass,.1) and bass["ci95"][0]>0,other=ge(tab["other"],0),four_stems=ge(tab["four_stems"],0),
       development=ge(panels["development"]["input_vs_parent"]["bass"],0),solo=ge(tab["solo"],-.1),absent=ge(tab["absent"],-.1))
    lower=panels["transfer"]["input_vs_teacher"]["bass"]["ci95"][0]
    save(out/"result.json",dict(plan_sha256=digest,endpoint_sha256=sha(out/"endpoint.json"),panels=panels,coverage=coverage,files=files,
        gain=end["gain"],criteria=checks,qualifies=all(checks.values()),matches_teacher=all(checks.values()) and lower is not None and lower>-.05,fit_device=end["device"]))
    print(checks,"teacher difference lower",lower,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("stage",choices=("fit","replay","score","report"))
    cli.add_argument("--plan",required=True,type=Path);cli.add_argument("--sha256",required=True);cli.add_argument("--output",required=True,type=Path)
    cli.add_argument("--panel",choices=("development","transfer"));a=cli.parse_args();p=read(a.plan)
    if sha(a.plan)!=a.sha256 or p["schema"]!="partial-drum-input-v1" or (a.stage=="score")!=(a.panel is not None) or any(
            sha(f)!=h for f,h in (p["input_bindings"]|p["source_bindings"]).items()):raise ValueError("Changed plan, sources, inputs or arguments")
    allowed(p);a.output.mkdir(parents=True,exist_ok=True)
    if a.stage=="report":report(p,a.sha256,a.output);return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError("Registered GPU unavailable")
    configure(p["seed"],"cuda")
    if runtime("cuda")!=p["training_runtime"]:raise ValueError("Registered runtime changed")
    children=systems(p,"cuda")
    if a.stage=="score":assess(p,a.sha256,a.output,children,a.panel)
    else:
        with record_lock(a.output/"fit.lock"):fit(p,a.sha256,a.output,children,a.stage=="replay")


if __name__=="__main__":main()
