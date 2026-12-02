"""Evaluate physical four-stem reconstructions and source-absence guards for a trained Bass/Vocal pair."""
import numpy as np
import torch

from . import bass_vocal_coupling as method, data
from .bass_vocal_training import parent_pair
from .joint_residual_training import read_audio,check_track
from .mask_teacher_training import render
from .peer_readout_training import allowed,read,record_lock,save,sha

METRICS=("Bass","Vocals","physical Other","quiet backing Other","isolated Bass","isolated Vocals",
         "absent Bass level","absent Vocals level","Other boundary error","Other high-frequency error")
CONTRASTS=(("coupled","parent"),("separate","parent"),("coupled","separate"))


@torch.inference_mode()
def measure(p,models,artists,item,roles,seen):
    warm=p["warmup_samples"];track=artists[item["id"]];check_track(track,item)
    device=next(models[2].parameters()).device
    error=torch.zeros(len(roles),len(METRICS),dtype=torch.float64,device=device);signal=torch.zeros(8,dtype=torch.float64,device=device)
    active=torch.zeros(3,dtype=torch.int64,device=device);hann=torch.hann_window(2048,periodic=True,dtype=torch.float64,device=device)
    for offset in item["offsets"]:
        allowed(p);w=read_audio(track,offset,p,seen);m,b,v,o=(w[k].to(device) for k in ("mixture","bass","vocals","other"))
        audio=torch.stack((m,b+.25*(m-b),b,v,m-b,m-v))
        mix=audio[...,warm:];targets=torch.stack((b,v,o,.25*o,b,v,torch.zeros_like(b),torch.zeros_like(v)))[...,warm:].double()
        power=targets.square().sum((1,2));power[6:]=mix[4:].double().square().sum((1,2));signal+=power
        active+=(targets[:3,:,:176400].reshape(3,2,4,44100).square().mean((1,3))>=1e-5).sum(1)
        drums=render(models[2],audio[:2],warm)
        for i,pair in enumerate(roles.values()):
            bp,vp=method.emit(pair,audio,warm)
            oth=mix[:2]-((drums+bp[:2])+vp[:2])
            pred=torch.stack((bp[0],vp[0],oth[0],oth[1],bp[2],vp[3],bp[4],vp[5]))
            e=pred.double()-targets;error[i,:8]+=e.square().sum((1,2))
            er=e[2];error[i,8]+=(er[:,128::128]-er[:,127:-1:128]).square().sum()
            error[i,9]+=torch.fft.rfft(er.unfold(-1,2048,1024)*hann)[...,186:].abs().square().sum()
    return {"signal":signal.tolist(),"errors":error.tolist(),"active":active.tolist(),"roles":list(roles)}


def collect(p,digest,out,models,panel,shard):
    parent=parent_pair(models);end=out/"endpoint.json";sealed=read(end);stored=out/"paired.pt"
    if sealed["plan_sha256"]!=digest or sealed["checkpoint_sha256"]!=sha(stored):raise ValueError("Require the complete sealed training run")
    roles={"parent":parent}
    for arm in method.RECIPE.arms:roles[arm]=method.deploy(parent,p["peers"],stored,sealed["checkpoint_sha256"],arm)
    artists=models[0]
    if panel=="development":
        ref=p["valid"];manifest=data.load_manifest(ref["path"],expected_split="valid",expected_sha256=ref["sha256"],verify_audio_hashes=False)
        artists={t.track_id:t for t in manifest.tracks}
    device=p.get("score_device","cpu")
    if next(parent.parameters()).device.type!=device:raise ValueError("Measurement device differs from the plan")
    folder=out/panel/device;folder.mkdir(parents=True,exist_ok=True);seen=set();h=sha(end)
    for i,item in enumerate(p[panel]):
        if i%shard[1]!=shard[0]:continue
        allowed(p);f=folder/f"{i:03d}.json";identity=dict(item,plan_sha256=digest,endpoint_sha256=h)
        if "score_device" in p:identity["device"]=device
        with record_lock(f.with_suffix(".lock")):
            if f.exists():
                if any(read(f).get(k)!=v for k,v in identity.items()):raise ValueError("A different artist or trained pair was already scored")
            else:save(f,identity|measure(p,models,artists,item,roles,seen))
        print(panel,i+1,item["artist"],flush=True)


def effects(row,a,b):
    ea,eb=(np.array(row["errors"])[row["roles"].index(k)] for k in (a,b))
    sig=np.array(row["signal"])
    s=lambda x:np.clip(10*np.log10((sig+1e-12)/(x[:8]+1e-12)),-60,60)
    gains=s(ea)-s(eb);level=10*np.log10((ea+1e-12)/(eb+1e-12))
    return np.r_[gains[:6],level[6:]]


def report(p,digest,out):
    end=sha(out/"endpoint.json");panels={};files={};device=p.get("score_device","cpu")
    for panel in ("transfer","development"):
        rows=[]
        for i,item in enumerate(p[panel]):
            f=out/panel/device/f"{i:03d}.json";r=read(f)
            if "score_device" in p and r.get("device")!=device:raise ValueError("Artist measurement device differs")
            if any(r.get(k)!=v for k,v in dict(item,plan_sha256=digest,endpoint_sha256=end).items()):raise ValueError("Unknown held recording")
            files[panel+"/"+f.name]=sha(f)
            if min(r["active"])>0:rows.append(r)
        pools={k:np.flatnonzero([r["root"]==k for r in rows]) for k in sorted({r["root"] for r in p[panel]})}
        counts={k:len(ix) for k,ix in pools.items()};comparisons={}
        checks={"coverage":len(pools)==(2 if panel=="transfer" else 1) and min(counts.values())>=(8 if panel=="transfer" else 10)}
        if min(counts.values())>0:
            rng=np.random.default_rng(p["seed"]);ix=np.column_stack([rng.choice(v,(20000,len(v))) for v in pools.values()])
            for a,b in CONTRASTS:
                x=np.stack([effects(r,a,b) for r in rows]);v=np.c_[x[:,:3],x[:,:3].mean(1)]
                comparisons[a+"_minus_"+b]={"mean_db":x.mean(0).tolist(),"per_corpus":{k:x[g].mean(0).tolist() for k,g in pools.items()},
                    "ci95_bass_vocal_other_joint":np.quantile(v[ix].mean(1),[.025,.975],axis=0).tolist()}
            x=comparisons["coupled_minus_parent"];m=x["mean_db"];bounds=x["ci95_bass_vocal_other_joint"]
            matched=comparisons["coupled_minus_separate"]
            checks.update(ordinary=min(m[:3])>0 and (panel!="transfer" or (m[0]+m[1])/2>=.04 and m[2]>=.03),
                confidence=min(bounds[0][2:])>0,per_corpus=all(sum(v[:3])>0 for v in x["per_corpus"].values()),
                quiet=m[3]>=-.05,isolated=min(m[4:6])>=-.10,absent=max(m[6:8])<=.25,bandwidth=max(m[8:])<=.10,
                matched=matched["mean_db"][2]>0 and matched["ci95_bass_vocal_other_joint"][0][3]>0)
        panels[panel]={"counts":counts,"active":len(rows),"effects":comparisons,"checks":checks}
    passed=all(bool(x["effects"]) and all(x["checks"].values()) for x in panels.values())
    save(out/("result-"+device+".json"),{"device":device,"plan_sha256":digest,"endpoint_sha256":end,"panels":panels,"files":files,
                               "metrics":list(METRICS),"qualifies":{"coupled":passed}})
