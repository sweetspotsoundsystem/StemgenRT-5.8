"""Collect artist-level training moments, fit drum decoder gains, and assess both folded endpoints."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import checkpoint, data, drum_waveform_calibration as method
from .joint_residual_training import check_track, read_audio
from .joint_teacher_training import configure
from .mask_teacher_training import render
from .peer_readout_training import allowed, read, record_lock, save, sha
from .vocal_symmetry_training import systems

METRICS = ("ordinary Drums","physical Other","quiet backing Other","isolated Drums","absent Drums level",
           "Other hop-boundary error","Other high-frequency error")
CONTRASTS = (("basis","parent"),("scalar","parent"),("basis","scalar"))


def activity(drums, other, warm):
    x = torch.stack((drums,other))[...,warm:warm+176400]
    return (x.double().reshape(2,2,4,44100).square().mean((1,3))>=1e-5).sum(1).numpy()


@torch.inference_mode()
def views(p, track, offset, seen, models):
    raw = read_audio(track,offset,p,seen)
    m,d,o = (raw[k] for k in ("mixture","drums","other"))
    warm = p["warmup_samples"]
    x = torch.stack((m,d+.25*(m-d),d,m-d))
    voice = render(models[-1],x[:2],warm)
    bass = models[3].render(F.pad(x[:2],(0,128)))
    if not torch.equal(bass.delayed_mixture[...,warm+128:],x[:2,:,warm:]):
        raise ValueError("Physical Bass alignment changed")
    peers = (bass.deployed[:,0,:,warm+128:],voice)
    truth = torch.stack((d,o,.25*o,d,torch.zeros_like(d)))[...,warm:]
    return x,truth,peers,activity(d,o,warm)


def predictions(mix, drums, peers):
    bass,voice = peers
    other = mix[:2]-((drums[:2]+bass)+voice)
    return torch.stack((drums[0],other[0],other[1],drums[2],drums[3]))


@torch.inference_mode()
def artist_moment(p, models, item, seen):
    drum = models[2]
    dim = drum.waveform_basis
    sums = torch.zeros((5,dim+1,dim+1),dtype=torch.float64)
    power = torch.zeros(5,dtype=torch.float64)
    active = np.zeros(2,dtype=np.int64)
    track = models[0][item["id"]]
    check_track(track,item)
    warm = p["warmup_samples"]
    for offset in item["offsets"]:
        allowed(p)
        x,truth,peers,act = views(p,track,offset,seen,models)
        pos = method.positions(p["scored_samples"],track.track_id,offset,p["seed"])
        drums,basis = method.sampled_basis(drum,x,warm,pos)
        err = predictions(x[...,warm:],drums,peers)[...,pos].double()-truth[...,pos].double()
        for j,(view,sign) in enumerate(((0,1),(0,-1),(1,-1),(2,1),(3,1))):
            columns = torch.cat((basis[view].double()*sign,err[j,...,None]),-1).flatten(0,1)
            sums[j] += columns.T@columns
            power[j] += x[view,:,warm:][:,pos].double().square().sum()
        active += act
    floors = torch.maximum(sums[:,-1,-1],.01*power).clamp_min(1e-12)
    moment = np.einsum("c,cij->ij",method.LOSS_WEIGHTS,(sums/floors[:,None,None]).numpy())
    if not np.isfinite(moment).all():
        raise ArithmeticError("Nonfinite drum training observations")
    return moment,active.tolist()


def fit_rows(p,digest,out,models,indices):
    folder = out/"fit"
    folder.mkdir(parents=True,exist_ok=True)
    seen = set()
    for i in indices:
        allowed(p)
        item = p["fit"][i]
        f = folder/f"{i:03d}.json"
        binary = f.with_suffix(".npz")
        with record_lock(f.with_suffix(".lock")):
            if f.exists():
                r=read(f)
                if (r["plan_sha256"]!=digest or r["item"]!=item or r["moments_sha256"]!=sha(binary)):
                    raise ValueError("Stored drum training moments changed")
            else:
                moment,active = artist_moment(p,models,item,seen)
                upper = moment[np.triu_indices(len(moment))]
                save(binary,{"upper":upper},binary=True)
                save(f,{"item":item,"plan_sha256":digest,"active":active,"moments_sha256":sha(binary),"dimension":len(moment)-1})
        print("fit",i+1,item["artist"],flush=True)


def collect_moment(p,digest,out,dimension):
    pools = {r["root"]:[] for r in p["fit"]}
    files={}
    tri=np.triu_indices(dimension+1)
    for i,item in enumerate(p["fit"]):
        f=out/"fit"/f"{i:03d}.json"
        r=read(f);binary=f.with_suffix(".npz")
        if (r["item"]!=item or r["plan_sha256"]!=digest or r["dimension"]!=dimension or sha(binary)!=r["moments_sha256"]):
            raise ValueError("Training receipt does not match this drum fit")
        files[f.name]=sha(f)
        if min(r["active"])>0:
            with np.load(binary,allow_pickle=False) as npz:
                upper=npz["upper"]
            if upper.shape!=tri[0].shape or not np.isfinite(upper).all():raise ValueError("Incomplete triangular moment")
            mat=np.empty((dimension+1,dimension+1));mat[tri]=upper;mat[tri[::-1]]=upper
            pools[item["root"]].append(mat)
    counts={k:len(v) for k,v in pools.items()}
    if len(counts)!=2 or min(counts.values())<8:raise ValueError("At least eight active training artists per corpus are required")
    return np.mean([np.mean(v,axis=0) for v in pools.values()],axis=0),files,counts


def fit(p,digest,out,models):
    parent=models[2]
    moment,files,counts=collect_moment(p,digest,out,parent.waveform_basis)
    arms={}
    for arm,coeff in method.solve(moment).items():
        model=method.fold(parent,coeff)
        arms[arm]={"delta":coeff.tolist(),"state_sha256":checkpoint.state_sha256(model.state_dict())}
    result={"schema":method.SCHEMA,"plan_sha256":digest,"files":files,"counts":counts,"dimension":parent.waveform_basis,
            "peers":p["peers"],"arms":arms}
    target=out/"endpoint.json"
    if target.exists() and read(target)!=result:raise ValueError("A sealed drum calibration conflicts with the fit")
    save(target,result)


@torch.inference_mode()
def score_artist(p,models,item,drum_models,seen):
    warm=p["warmup_samples"]
    track=models[0][item["id"]];check_track(track,item)
    error=torch.zeros(len(drum_models),len(METRICS),dtype=torch.float64)
    signal=torch.zeros(5,dtype=torch.float64)
    active=np.zeros(2,dtype=np.int64)
    hann=torch.hann_window(2048,periodic=True,dtype=torch.float64)
    for offset in item["offsets"]:
        allowed(p)
        x,truth,peers,act=views(p,track,offset,seen,models)
        active+=act
        energy=truth.double().square().sum((1,2));energy[4]=x[3,:,warm:].double().square().sum()
        signal+=energy
        for i,drum in enumerate(drum_models.values()):
            z=render(drum,x,warm)
            e=predictions(x[...,warm:],z,peers).double()-truth.double()
            error[i,:5]+=e.square().sum((1,2))
            other=e[1]
            error[i,5]+=(other[:,128::128]-other[:,127:-1:128]).square().sum()
            error[i,6]+=torch.fft.rfft(other.unfold(-1,2048,1024)*hann)[...,186:].abs().square().sum()
    return {"active":active.tolist(),"signal":signal.tolist(),"errors":error.tolist(),"roles":list(drum_models)}


def observe(p,digest,out,models,panel,indices):
    if panel=="development":
        ref=p["valid"];records=data.load_manifest(ref["path"],expected_split="valid",expected_sha256=ref["sha256"],verify_audio_hashes=False)
        models=({r.track_id:r for r in records.tracks},*models[1:])
    endpoint=out/"endpoint.json";end=sha(endpoint)
    if read(endpoint)["plan_sha256"]!=digest:raise ValueError("Different drum training plan")
    drums={"parent":models[2],**{a:method.deploy(models[2],p["peers"],endpoint,end,a) for a in method.ARMS}}
    folder=out/panel/"cpu";folder.mkdir(parents=True,exist_ok=True);seen=set()
    for i in indices:
        allowed(p)
        item=p[panel][i];f=folder/f"{i:03d}.json"
        identity=dict(item,plan_sha256=digest,endpoint_sha256=end)
        with record_lock(f.with_suffix(".lock")):
            if f.exists():
                if any(read(f).get(k)!=v for k,v in identity.items()):raise ValueError("Different drum scoring inputs")
            else:save(f,identity|score_artist(p,models,item,drums,seen))
        print(panel,i+1,item["artist"],flush=True)


def deltas(row,arm,base):
    a,b=(np.array(row["errors"])[row["roles"].index(k)] for k in (arm,base))
    score=lambda e:np.clip(10*np.log10((np.array(row["signal"])+1e-12)/(e[:5]+1e-12)),-60,60)
    x=score(a)-score(b);levels=10*np.log10((a+1e-12)/(b+1e-12))
    x[4]=levels[4]
    return np.r_[x,levels[5:]]


def report(p,digest,out):
    end=sha(out/"endpoint.json");panels={};files={}
    for panel in ("transfer","development"):
        rows=[]
        for i,item in enumerate(p[panel]):
            f=out/panel/"cpu"/f"{i:03d}.json";r=read(f)
            if any(r.get(k)!=v for k,v in dict(item,plan_sha256=digest,endpoint_sha256=end).items()):raise ValueError("Different held drum record")
            files[panel+"/"+f.name]=sha(f)
            if min(r["active"])>0:rows.append(r)
        groups={k:np.flatnonzero([r["root"]==k for r in rows]) for k in sorted({r["root"] for r in p[panel]})}
        counts={k:len(ix) for k,ix in groups.items()}
        effects={};checks={"coverage":min(counts.values())>=(8 if panel=="transfer" else 10)}
        if min(counts.values())>0:
            rng=np.random.default_rng(p["seed"]);ids=np.column_stack([rng.choice(ix,(20000,len(ix))) for ix in groups.values()])
            for a,b in CONTRASTS:
                values=np.stack([deltas(r,a,b) for r in rows])
                scores=np.c_[values[:,:2],values[:,:2].mean(1)]
                effects[a+"_minus_"+b]={"mean_db":values.mean(0).tolist(),"per_corpus":{k:values[ix].mean(0).tolist() for k,ix in groups.items()},
                    "ci95":np.quantile(scores[ids].mean(1),[.025,.975],axis=0).tolist()}
            top=effects["basis_minus_parent"];extra=effects["basis_minus_scalar"]
            m=top["mean_db"];lo=top["ci95"][0]
            checks.update(ordinary=min(m[:2])>0 and (panel!="transfer" or m[0]>=.04 and m[1]>=.03),
                paired=min(lo[1:])>0,per_corpus=all(sum(v[:2])>0 for v in top["per_corpus"].values()),
                quiet=m[2]>=-.05,isolated=m[3]>=-.10,absent=m[4]<=.25,bandwidth=max(m[5:])<=.10,
                added_value=extra["mean_db"][1]>0 and extra["ci95"][0][2]>0)
        panels[panel]={"counts":counts,"active":len(rows),"effects":effects,"checks":checks}
    qualifies=all(v["effects"] and all(v["checks"].values()) for v in panels.values())
    save(out/"result-cpu.json",{"plan_sha256":digest,"endpoint_sha256":end,"metrics":list(METRICS),"panels":panels,
                               "files":files,"qualifies":{"basis":qualifies}})


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("statistics","fit","score","report"))
    ap.add_argument("--plan",type=Path,required=True);ap.add_argument("--sha256",required=True)
    ap.add_argument("--output",type=Path,required=True);ap.add_argument("--panel",choices=("transfer","development"))
    ap.add_argument("--shard",nargs=2,type=int,default=(0,1),metavar=("INDEX","COUNT"))
    args=ap.parse_args();p=read(args.plan)
    if (sha(args.plan)!=args.sha256 or p["schema"]!=method.SCHEMA
            or any(sha(f)!=v for f,v in (p["input_bindings"]|p["source_bindings"]).items())
            or len({r["artist"] for k in ("fit","transfer","development") for r in p[k]})!=sum(len(p[k]) for k in ("fit","transfer","development"))):
        raise ValueError("Require the registered drum calibration and distinct fitting and evaluation artists")
    shard,count=args.shard
    if (count<1 or not 0<=shard<count or (args.stage=="score")!=(args.panel is not None)
            or args.stage in ("fit","report") and (shard,count)!=(0,1)):
        ap.error("Invalid stage, panel or shard")
    allowed(p);configure(p["seed"],"cpu");args.output.mkdir(parents=True,exist_ok=True)
    if args.stage=="report":
        report(p,args.sha256,args.output);return
    models=systems(p,"cpu")
    if args.stage=="fit":
        with record_lock(args.output/"fit.lock"):fit(p,args.sha256,args.output,models)
    elif args.stage=="statistics":
        fit_rows(p,args.sha256,args.output,models,range(shard,len(p["fit"]),count))
    else:observe(p,args.sha256,args.output,models,args.panel,range(shard,len(p[args.panel]),count))
