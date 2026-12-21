"""Compare a real fader edit and full, untouched recordings on disjoint artists."""
from contextlib import ExitStack
import math

import numpy as np
import soundfile as sf
import torch
from torch.nn import functional as F

from . import data, fader_null as fader
from .joint_residual_training import check_track, read_audio
from .peer_readout_training import allowed, read, record_lock, save, sha

ROLES = ("parent", "supervised", "difference")
PAIRS = (("difference","supervised"), ("difference","parent"), ("supervised","parent"))
METRICS = ("drums_sdr","bass_sdr","vocals_sdr","other_sdr","four_stem_sdr","wrong_null",
           "bass_null","bass_transfer","bass_solo","vocals_solo","bass_absent","vocals_absent","quiet_other")
HOP = fader.HOP


def stereo(handle, start, frames, device):
    handle.seek(start)
    wave = handle.read(frames, dtype="float32", always_2d=True)
    if wave.shape != (frames,2):
        raise ValueError("Short read from a registered full song")
    return torch.from_numpy(np.ascontiguousarray(wave.T)).to(device)


@torch.inference_mode()
def full_song(track, ensembles, device, block=1024*HOP):
    """Prime one hop, carry every recurrent state and score every physical sample through partial EOF."""
    frames = track.effective_frames
    if block < HOP or block % HOP or frames < 1:
        raise ValueError("Invalid song length or streaming block")
    signal = torch.zeros(4, device=device, dtype=torch.float64)
    errors = {role:torch.zeros_like(signal) for role in ensembles}
    maximum = {role:0. for role in ensembles}
    states = {}
    with ExitStack() as stack:
        handles = {s:stack.enter_context(sf.SoundFile(track.files[s].path)) for s in ("mixture",*fader.SOURCES)}
        if any(f.channels!=2 or f.samplerate!=fader.RATE or len(f)<frames for f in handles.values()):
            raise ValueError("A registered full song has a different rate, length or channel layout")
        first = stereo(handles["mixture"],0,min(HOP,frames),device)
        first = F.pad(first,(0,HOP-first.shape[-1]))[None]
        for role, group in ensembles.items():
            states[role] = {stem:child.render(first).state for stem,child in group.items()}
        for start in range(0,frames,block):
            n = min(block, frames-start)
            mixture = stereo(handles["mixture"],start,n,device)
            truth = torch.stack([stereo(handles[s],start,n,device) for s in fader.SOURCES]).double()
            signal += truth.square().sum((-1,-2))
            count = max(0,min(n,frames-start-HOP))
            future = stereo(handles["mixture"],min(start+HOP,frames),count,device)
            future = F.pad(future,(0,math.ceil(n/HOP)*HOP-count))[None]
            for role, group in ensembles.items():
                parts=[]
                for stem,child in group.items():
                    out=child.render(future,states[role][stem])
                    states[role][stem]=out.state
                    if not torch.equal(out.delayed_mixture[0,:,:n],mixture):
                        raise ValueError("Full-song reference and stream delay differ")
                    parts.append(out.deployed[0,0,:,:n])
                subtotal=(parts[0]+parts[1])+parts[2]
                estimated=torch.stack((*parts,mixture-subtotal))
                residual=float((estimated.double().sum(0)-mixture.double()).abs().max())
                maximum[role]=max(residual,maximum[role])
                errors[role]+=(estimated.double()-truth).square().sum((-1,-2))
    if max(maximum.values())>2e-6:
        raise ArithmeticError("The aligned estimates do not conserve the original mix")
    return dict(frames=frames,channels=2,signal=signal.tolist(),errors={k:v.tolist() for k,v in errors.items()},
                conservation_max=maximum,block_samples=block)


def energy(x):
    return float(x.double().square().sum())


@torch.inference_mode()
def probes(p, track, item, groups, seen, device):
    warm=p["warmup_samples"]; rows=[]
    for at in (item["offsets"][0],item["offsets"][-1]):
        media=read_audio(track,at,p,seen)
        m,b,v,o=(media[k].to(device) for k in ("mixture","bass","vocals","other"))
        event=fader.find_event(media["bass"],media["drums"],warm)
        guards=torch.stack((b,v,m-b,m-v,b+.25*(m-b)))
        if event is not None:
            pair,delta,_=fader.intervention(m,b,event)
            waves=torch.cat((pair,pair[:1],guards))
        else:
            waves=guards
        recorded={}
        aux=[b[...,warm:],v[...,warm:],torch.zeros_like(b[...,warm:]),torch.zeros_like(v[...,warm:]),.25*o[...,warm:]]
        guard_signal=[energy(z) for z in (aux[0],aux[1],guards[2,:,warm:],guards[3,:,warm:],aux[4])]
        for role,group in groups.items():
            out=fader.render(group,waves,warm)
            null=fader.null_statistics(out[:3],waves[:3],delta,event,warm) if event is not None else None
            guard_outputs=out[-5:]
            err=[energy(guard_outputs[i,s].double()-t.double()) for i,(s,t) in enumerate(zip((1,2,1,2,3),aux,strict=True))]
            recorded[role]=dict(null=null,guard_errors=err)
        rows.append(dict(offset=at,event=event,guard_signal=guard_signal,outputs=recorded))
    return rows


def collect(p,digest,out,models,panel,*,training=None,challenge=None):
    if training is None:
        from . import fader_training as training
    endpoint=out/"endpoint.json";end=read(endpoint);weights=out/"paired.pt"
    if end["plan_sha256"]!=digest or end["checkpoint_sha256"]!=sha(weights):
        raise ValueError("The song comparison requires both registered completed fits")
    parent=fader.peer_models(models)
    ensembles={"parent":parent,**{arm:training.deploy(parent,weights,end["checkpoint_sha256"],arm) for arm in training.RECIPE.arms}}
    device=next(parent.parameters()).device
    if device.type!="cuda":raise ValueError("The song assessment requires the registered CUDA device")
    tracks=models[0]
    if panel=="development":
        v=p["valid"];manifest=data.load_manifest(v["path"],expected_sha256=v["sha256"],expected_split="valid",verify_audio_hashes=False)
        tracks={t.track_id:t for t in manifest.tracks}
    folder=out/panel/"cuda";folder.mkdir(parents=True,exist_ok=True)
    seen=set()
    for i,item in enumerate(p[panel]):
        allowed(p);path=folder/f"{i:03}.json";track=tracks[item["id"]];check_track(track,item)
        ident=dict(item=item,plan_sha256=digest,endpoint_sha256=sha(endpoint),device=str(device))
        with record_lock(path.with_suffix(".lock")):
            if path.exists():
                if any(read(path)[k]!=v for k,v in ident.items()):raise ValueError("Different endpoint or recording in a saved score")
            else:
                checks={s:sha(track.files[s].path) for s in ("mixture",*fader.SOURCES)}
                if any(v!=track.files[s].sha256 for s,v in checks.items()):raise ValueError("The registered multitrack bytes changed")
                seen.add(track.track_id)
                score=full_song(track,ensembles,device)
                guards=probes(p,track,item,ensembles,seen,device)
                row=ident|dict(media_sha256=checks,song=score,probes=guards)
                if challenge is not None:
                    row["challenge"]=challenge(p,tracks,item,ensembles,seen,device)
                save(path,row)
        print(panel,i+1,item["artist"],track.effective_frames,flush=True)


def gain(old,new):
    return float(10*np.log10(max(old,1e-20)/max(new,1e-20)))


def effects(row,candidate,baseline):
    song=row["song"];a=song["errors"][candidate];b=song["errors"][baseline]
    ordinary=[gain(y,x) if sig/(2*song["frames"])>1e-5 else None for x,y,sig in zip(a,b,song["signal"],strict=True)]
    joint=float(np.mean(ordinary)) if all(x is not None for x in ordinary) else None
    wrong=target=transfer=None
    events=[(x["outputs"][candidate]["null"],x["outputs"][baseline]["null"]) for x in row["probes"] if x["event"] is not None]
    if events:
        def pooled(ix):
            return np.sum([x[ix]["error_energy"] for x in events],0)
        new,old=pooled(0),pooled(1)
        wrong=gain(old[[0,2,3]].sum(),new[[0,2,3]].sum())
        target=gain(old[1],new[1])
        transfer=sum(x["bass_dot"]-y["bass_dot"] for x,y in events)/sum(x["target_energy"] for x,_ in events)
    def guard(k):
        active=[x for x in row["probes"] if x["guard_signal"][k]/(2*row["probe_frames"])>1e-5]
        if not active:return None
        def error(role):return sum(x["outputs"][role]["guard_errors"][k] for x in active)
        return gain(error(baseline),error(candidate))
    return dict(zip(METRICS,[*ordinary,joint,wrong,target,transfer,*(guard(i) for i in range(5))],strict=True))


def aggregate(rows,seed):
    reports={}
    for candidate,baseline in PAIRS:
        artists=[(r["item"]["root"],effects(r,candidate,baseline)) for r in rows]
        rng=np.random.default_rng(seed);metrics={}
        for key in METRICS:
            means=[];sample=[];counts={}
            for root in sorted({r for r,_ in artists}):
                vals=np.array([d[key] for r,d in artists if r==root and d[key] is not None])
                counts[root]=len(vals)
                if not len(vals):continue
                means.append(vals.mean());sample.append(vals[rng.integers(len(vals),size=(20000,len(vals)))].mean(1))
            if len(means)!=len(counts):
                metrics[key]=dict(mean=None,ci95=[None,None],artists=counts)
            else:
                metrics[key]=dict(mean=float(np.mean(means)),ci95=np.quantile(np.mean(sample,axis=0),[.025,.975]).tolist(),artists=counts)
        reports[candidate+"_vs_"+baseline]=metrics
    return reports


def decisions(panels,limits):
    matched=panels["transfer"]["difference_vs_supervised"]
    parent=panels["transfer"]["difference_vs_parent"]
    dev=panels["development"]["difference_vs_parent"]
    dev_match=panels["development"]["difference_vs_supervised"]
    def value(metric):return -math.inf if metric is None else metric
    def at(table,key,n=2):
        return value(table[key]["mean"] if n==2 else table[key]["ci95"][n])
    return dict(full_song_bass=at(parent,"bass_sdr")>=limits["bass_gain"] and at(matched,"bass_sdr",0)>0,
        full_song_joint=at(parent,"four_stem_sdr")>0,
        other_sources=all(at(parent,k)>=limits["source_floor"] for k in ("drums_sdr","vocals_sdr","other_sdr")),
        wrong_stems=at(matched,"wrong_null")>=limits["null_gain"] and at(matched,"wrong_null",0)>0,
        bass_difference=at(matched,"bass_null")>=limits["bass_null_floor"],
        guards=all(at(parent,k)>=v for k,v in limits["guards"].items()),
        development=at(dev,"bass_sdr")>0 and at(dev,"four_stem_sdr")>=0 and at(dev_match,"wrong_null")>0,
        event_coverage=min(matched["wrong_null"]["artists"].values())>=8 and sum(dev_match["wrong_null"]["artists"].values())>=8)


def report(p,digest,out):
    panels={};files={};coverage={}
    for panel in ("development","transfer"):
        rows=[]
        for i,item in enumerate(p[panel]):
            path=out/panel/"cuda"/f"{i:03}.json";r=read(path)
            if r["plan_sha256"]!=digest or r["endpoint_sha256"]!=sha(out/"endpoint.json") or r["item"]!=item:
                raise ValueError("Assessment inventory changed")
            r["probe_frames"]=p["scored_samples"];rows.append(r);files[panel+"/"+path.name]=sha(path)
        panels[panel]=aggregate(rows,p["seed"])
        coverage[panel]=dict(songs=len(rows),frames=sum(r["song"]["frames"] for r in rows),
            events=sum(x["event"] is not None for r in rows for x in r["probes"]))
    tests=decisions(panels,p["thresholds"])
    save(out/"result-cuda.json",dict(plan_sha256=digest,endpoint_sha256=sha(out/"endpoint.json"),files=files,panels=panels,
         coverage=coverage,criteria=tests,qualifies=all(tests.values())))
    print(coverage,tests,flush=True)
