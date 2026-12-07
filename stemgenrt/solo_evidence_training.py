"""Fit and audit causal solo detection with separate artists for learning and threshold calibration."""
import argparse
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from . import checkpoint, conditioned_bass_confirmation as confirmation, data, drum_conditioned_bass as cascade
from . import drum_conditioned_report as metrics, drum_conditioned_training as audio, fader_null, solo_evidence as model
from .bandwise_drum_blend import teacher_gain
from .joint_residual_training import check_track, read_audio
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, record_lock, save, sha
from .vocal_symmetry_training import systems


@torch.inference_mode()
def collect(peers, media, warm, device):
    m,b=media["mixture"],media["bass"]
    waves=torch.stack((m,b,b+.125*(m-b),m-b))
    bass,drums,vocals=[cascade.stream(peers[k],waves,device) for k in ("bass","drums","vocals")]
    state=None;features=[];activity=[]
    for left in range(0,waves.shape[-1],cascade.BLOCK):
        sl=slice(left,left+cascade.BLOCK)
        x,active,state=model.evidence(*(w[...,sl].to(device) for w in (waves,bass,drums,vocals)),state)
        features.append(x);activity.append(active)
    x=torch.cat(features,1);active=torch.cat(activity,1)
    first=warm//cascade.HOP
    count=min(32,x.shape[1]-first)
    if count<=0 or warm%cascade.HOP:raise ValueError("Invalid scored detector interval")
    positions=first+torch.arange(count,device=device)*(x.shape[1]-first-1)//max(count-1,1)
    return {kind:x[j,positions][active[j,positions]].cpu() for j,kind in enumerate(model.KINDS)}


def fit_router(samples, learners, calibrators, device):
    if torch.device(device).type!="cuda":raise RuntimeError("Fit all solo detection parameters and thresholds on CUDA")
    if (len(learners)!=16 or len(calibrators)!=8 or set(learners)&set(calibrators)
            or set(samples)!=set(learners)|set(calibrators)):
        raise ValueError("Unexpected artist split for solo detection")
    neg=("original","quiet_backing","absent")
    def moments(group):
        means=[];seconds=[]
        for artist in learners:
            for kind in group:
                x=samples[artist][kind].to(device)
                if len(x)==0:raise ValueError("No active fitting probes for a registered class")
                means.append(x.mean(0));seconds.append(x.T@x/len(x))
        mu=torch.stack(means).mean(0)
        return mu,torch.stack(seconds).mean(0)-torch.outer(mu,mu)
    pos,sp=moments(("solo",));minus,sn=moments(neg)
    cov=.5*(sp+sn)
    stabilized=.8*cov+.2*torch.diag(cov.diag())+.001*torch.eye(model.DIM,dtype=torch.float64,device=device)
    linear=torch.linalg.solve(stabilized,pos-minus)
    weights=dict(linear=linear,bias=-.5*torch.dot(pos+minus,linear))
    for arm in model.ARMS:
        values=[];masses=[]
        for artist in calibrators:
            for kind in neg:
                x=samples[artist][kind].to(device)
                if not len(x):raise ValueError("No active operating-point probes")
                y=model.score(x,weights,arm)
                values.append(y);masses.append(torch.full_like(y,1/(len(calibrators)*len(neg)*len(x))))
        scores,order=torch.sort(torch.cat(values),stable=True)
        cdf=torch.cat(masses)[order].cumsum(0)
        qs=torch.tensor((.98,.995),device=device,dtype=torch.float64)*cdf[-1]
        weights[arm+"_thresholds"]=scores[torch.searchsorted(cdf,qs).clamp(max=len(cdf)-1)]
    if not all(torch.isfinite(v).all() for v in weights.values()):raise ArithmeticError("Nonfinite Bass router")
    return weights


def fit(p,digest,directory,children,replay):
    peers=fader_null.peer_models(children);device=next(peers.parameters()).device
    if device.type!="cuda":raise RuntimeError("Gather calibration audio features on CUDA")
    folder=directory/"artists";folder.mkdir(exist_ok=True)
    samples={};files={};seen=set()
    for i,item in enumerate(p["fit"]):
        allowed(p);path=folder/f"{i:03}.pt";track=children[0][item["id"]];check_track(track,item)
        if not path.exists():
            if replay:raise ValueError("Missing saved artist features")
            groups={k:[] for k in model.KINDS}
            for point in item["passages"]:
                allowed(p);collected=collect(peers,read_audio(track,point["offset"],p,seen),p["warmup_samples"],device)
                for k,v in collected.items():groups[k].append(v)
            groups={k:torch.cat(v) for k,v in groups.items()}
            checkpoint._atomic_save(path,dict(plan_sha256=digest,item=item,device=str(device),
                 state_sha256=checkpoint.state_sha256(groups),features=groups))
        doc=torch.load(path,weights_only=True,map_location="cpu");features=doc["features"]
        if (doc["plan_sha256"]!=digest or doc["item"]!=item or doc["device"]!=str(device)
                or checkpoint.state_sha256(features)!=doc["state_sha256"] or tuple(features)!=model.KINDS
                or any(v.ndim!=2 or v.shape[1]!=model.DIM or len(v)>32*len(item["passages"]) or v.dtype!=torch.float64 for v in features.values())):
            raise ValueError("Changed artist observations")
        samples[item["artist"]]=features;files[path.name]=sha(path)
        print("features",i+1,item["artist"],flush=True)
    allowed(p);obj=p["objective"]
    weights={k:v.cpu() for k,v in fit_router(samples,obj["learning_artists"],obj["threshold_artists"],device).items()}
    state=checkpoint.state_sha256(weights);path=directory/"router.pt"
    if replay or path.exists():
        old=torch.load(path,weights_only=True,map_location="cpu")
        if old["plan_sha256"]!=digest or old["state_sha256"]!=state or old["files"]!=files:raise ValueError("Different recovered router")
    else:
        checkpoint._atomic_save(path,dict(schema=model.SCHEMA,device=str(device),plan_sha256=digest,peers=p["peers"],
            teacher=p["teacher"],single_ball=p["single_ball"],weights=weights,state_sha256=state,files=files))
    counts={k:{c:len(x) for c,x in v.items()} for k,v in samples.items()}
    end=dict(device=str(device),plan_sha256=digest,checkpoint_sha256=sha(path),state_sha256=state,files=files,
             weights={k:v.tolist() for k,v in weights.items()},counts=counts,
             learning_artists=obj["learning_artists"],threshold_artists=obj["threshold_artists"])
    endpoint=directory/"endpoint.json"
    if replay:
        if end!=read(endpoint):raise ArithmeticError("GPU replay did not reproduce the router")
        save(directory/"recovery-verification.json",dict(device=str(device),plan_sha256=digest,endpoint_sha256=sha(endpoint),identical_coefficients=True))
    else:save(endpoint,end)
    print("CUDA operating points",{k:end["weights"][k+"_thresholds"] for k in model.ARMS},flush=True)


@torch.inference_mode()
def measure(peers,mix,truth,start,gain,strength,weights,device,*,arms=model.ARMS):
    if start%cascade.HOP:raise ValueError("Score from a physical hop")
    names=("parent","teacher","strict",*arms)
    def zeros(*shape):return torch.zeros(*shape,dtype=torch.float64,device=device)
    mass=zeros(len(mix));signal=zeros(len(mix),4)
    errors={k:zeros(len(mix),4) for k in names};closure={k:zeros(len(mix)) for k in names}
    routing={k:zeros(len(mix),4) for k in arms}
    for left,m,d,v,pred,gates,active in model.blocks(peers,mix,device,gain,strength,weights,arms=arms):
        first=max(0,start-left);n=m.shape[-1]
        if first>=n:continue
        region=slice(left+first,left+n)
        targets=torch.stack([truth[k][...,region].to(device) for k in fader_null.SOURCES],1).double()
        m,d,v=(x[...,first:] for x in (m,d,v))
        signal+=targets.square().sum((2,3));mass+=m.double().square().sum((1,2))
        for name in names:
            b=pred[name][...,first:]
            outputs=torch.stack((d,b,v,m-((d+b)+v)),1).double()
            errors[name]+=(outputs-targets).square().sum((2,3))
            closure[name]=torch.maximum(closure[name],(outputs.sum(1)-m).abs().amax((1,2)))
        delta=(pred["strict"][...,first:].double()-pred["teacher"][...,first:].double()).square().sum(1)
        is_active=active[:,first//cascade.HOP:]
        length=n-first;pad=(-length)%cascade.HOP
        counts=torch.full((is_active.shape[-1],),cascade.HOP,device=device,dtype=torch.float64);counts[-1]-=pad
        for arm in arms:
            gate=gates[arm][...,first:].double();mean=F.pad(gate,(0,pad)).unflatten(-1,(-1,cascade.HOP)).sum(-1)/counts
            routing[arm]+=torch.stack(((mean*is_active).sum(1),is_active.sum(1),(gate.square()*delta).sum(1),delta.sum(1)),1)
    if any(v.max().item()>2e-6 for v in closure.values()):raise ArithmeticError("Routed output lost mixture closure")
    es={k:v.tolist() for k,v in errors.items()};cs={k:v.tolist() for k,v in closure.items()};gs={k:v.tolist() for k,v in routing.items()}
    return [dict(frames=mix.shape[-1]-start,mix_energy=float(mass[i]),signal=signal[i].tolist(),errors={k:v[i] for k,v in es.items()},
                 closure={k:v[i] for k,v in cs.items()},routing={k:v[i] for k,v in gs.items()}) for i in range(len(mix))]


def assess(p,digest,out,children,label):
    peers=fader_null.peer_models(children);device=next(peers.parameters()).device
    end=out/"endpoint.json";weights=model.load_weights(p,out/"router.pt",read(end)["checkpoint_sha256"],digest,device)
    gain=teacher_gain(p,device);strength=model.strict_strength(p,device);tracks=children[0]
    if label=="development":
        ref=p["valid"];manifest=data.load_manifest(ref["path"],expected_split="valid",expected_sha256=ref["sha256"],verify_audio_hashes=False)
        tracks={t.track_id:t for t in manifest.tracks}
    folder=out/label;folder.mkdir(exist_ok=True)
    for i,item in enumerate(p[label]):
        allowed(p);path=folder/f"{i:03}.json";identity=dict(item=item,plan_sha256=digest,endpoint_sha256=sha(end),device=str(device))
        with record_lock(path.with_suffix(".lock")):
            if path.exists():
                old=read(path)
                if any(old[k]!=v for k,v in identity.items()):raise ValueError("Saved router assessment differs")
                continue
            track=tracks[item["id"]];check_track(track,item);media=audio.recording(track)
            args=(gain,strength,weights,device)
            song,=measure(peers,media["mixture"][None],{s:media[s][None] for s in fader_null.SOURCES},0,*args);guards=[]
            for offset in (item["offsets"][0],item["offsets"][-1]):
                allowed(p);n=p["warmup_samples"]+p["scored_samples"]
                batch,refs=audio.views({k:v[...,offset:offset+n] for k,v in media.items()},True)
                solo,absent=measure(peers,batch[1:],{s:v[1:] for s,v in refs.items()},p["warmup_samples"],*args)
                guards.append(dict(offset=offset,solo=solo,absent=absent))
            save(path,identity|dict(song=song,guards=guards,media_sha256={k:track.files[k].sha256 for k in media}))
            del media,batch,refs
        print(label,i+1,item["artist"],flush=True)


def report(p,digest,out):
    endpoint=out/"endpoint.json";end=read(endpoint)
    if end["plan_sha256"]!=digest or sha(out/"router.pt")!=end["checkpoint_sha256"]:raise ValueError("Changed routing calibration")
    pairs=[(k,ref) for k in model.ARMS for ref in ("parent","teacher","strict")]+[("discriminant","ratio"),("teacher","parent"),("strict","parent")]
    panels,decisions,routes,intervals,coverage,files={},{},{},{},{},{}
    for label in ("development","transfer"):
        docs=[]
        for i,item in enumerate(p[label]):
            file=out/label/f"{i:03}.json";doc=read(file)
            if doc["item"]!=item or doc["device"]!="cuda:0" or doc["plan_sha256"]!=digest or doc["endpoint_sha256"]!=sha(endpoint):
                raise ValueError("Incomplete router assessment")
            docs.append(doc);files[label+"/"+file.name]=sha(file)
        panels[label]=metrics.cohort(docs,p["seed"],comparisons=pairs);roots=sorted({d["item"]["root"] for d in docs})
        coverage[label]=dict(songs=len(docs),frames=sum(d["song"]["frames"] for d in docs))
        routes[label]={};intervals[label]={}
        for arm in model.ARMS:
            groups={tag:[] for tag in roots}
            for doc in docs:
                bs=metrics.per_artist(doc,arm,"parent")["bass"]
                if bs is not None:groups[doc["item"]["root"]].append(bs)
            intervals[label][arm]=confirmation.summarize(groups,p["seed"]);routes[label][arm]={}
            for kind in ("ordinary","solo","absent"):
                duty={tag:[] for tag in roots};capture={tag:[] for tag in roots}
                for doc in docs:
                    cells=[doc["song"]] if kind=="ordinary" else [g[kind] for g in doc["guards"]]
                    a,n,c,den=(sum(cell["routing"][arm][j] for cell in cells) for j in range(4))
                    root=doc["item"]["root"]
                    if n:duty[root].append(a/n)
                    if den>1e-24:capture[root].append(c/den)
                routes[label][arm][kind]=dict(duty=confirmation.summarize(duty,p["seed"]),energy_fraction=confirmation.summarize(capture,p["seed"]))
    for arm in model.ARMS:
        t=panels["transfer"];base=t[arm+"_vs_parent"];ref=t[arm+"_vs_teacher"]
        duty=routes["transfer"][arm]
        def ge(stat,th):return stat["mean"] is not None and stat["mean"]>=th
        decisions[arm]=dict(bass=ge(base["bass"],.10) and intervals["transfer"][arm]["ci975"][0]>0,
            four=ge(base["four_stems"],0),solo=ge(base["solo"],-.055),absent=ge(base["absent"],-.10),
            retain_bass=ge(ref["bass"],-.015),retain_other=ge(ref["other"],-.03),
            beats_strict=ge(t[arm+"_vs_strict"]["bass"],.01),development=ge(panels["development"][arm+"_vs_parent"]["bass"],0),
            solo_duty=ge(duty["solo"]["duty"],.50),ordinary_duty=duty["ordinary"]["duty"]["mean"] is not None and duty["ordinary"]["duty"]["mean"]<=.15)
    passed={k:all(v.values()) for k,v in decisions.items()}
    save(out/"result.json",dict(plan_sha256=digest,endpoint_sha256=sha(endpoint),fit_device=end["device"],files=files,
        panels=panels,intervals=intervals,routing=routes,criteria=decisions,qualified_arms=passed,qualifies=any(passed.values()),coverage=coverage))
    print("Solo evidence transfer",passed,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("stage",choices=("fit","replay","score","report"))
    cli.add_argument("--panel",choices=("development","transfer"));cli.add_argument("--plan",type=Path,required=True)
    cli.add_argument("--sha256",required=True);cli.add_argument("--output",type=Path,required=True)
    a=cli.parse_args();p=read(a.plan)
    if (sha(a.plan)!=a.sha256 or p["schema"]!=model.SCHEMA or (a.stage=="score")!=(a.panel is not None)
            or any(sha(f)!=h for f,h in (p["source_bindings"]|p["input_bindings"]).items())):raise ValueError("Changed solo router plan or sources")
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
