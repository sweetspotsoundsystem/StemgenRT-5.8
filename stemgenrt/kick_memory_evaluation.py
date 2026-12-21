"""No-fit assessment of past kick exemplars on continuous, untouched recordings."""
import argparse
from contextlib import ExitStack
import hashlib
import math
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.nn import functional as F

from . import data, fader_null as fader, kick_memory as memory
from .fader_evaluation import stereo
from .joint_residual_training import check_track, read_audio
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, record_lock, save, sha
from .vocal_symmetry_training import systems

ROLES=("original","same","foreign")
PAIRS=(("same","original"),("same","foreign"),("foreign","original"))
HOP=128
BLOCK=1024*HOP


def rank(seed,*parts):
    return hashlib.sha256(repr((seed,*parts)).encode()).hexdigest()


def verify_media(track,keys):
    hashes={s:sha(track.files[s].path) for s in keys}
    if any(h!=track.files[s].sha256 for s,h in hashes.items()):raise ValueError("Changed audio file for "+track.track_id)
    return hashes


@torch.inference_mode()
def blocks(track,peers,frames,with_truth):
    """Expose aligned copies of original physical samples, carrying all network state to EOF."""
    device=next(peers.parameters()).device
    with ExitStack() as stack:
        keys=("mixture",*fader.SOURCES) if with_truth else ("mixture",)
        handles={s:stack.enter_context(sf.SoundFile(track.files[s].path)) for s in keys}
        if any(f.samplerate!=44100 or f.channels!=2 or len(f)<frames for f in handles.values()):
            raise ValueError("Changed full-song layout")
        first=stereo(handles["mixture"],0,min(HOP,frames),device)
        first=F.pad(first,(0,HOP-first.shape[-1]))[None]
        states={s:child.render(first).state for s,child in peers.items()}
        for at in range(0,frames,BLOCK):
            n=min(BLOCK,frames-at);received=min(n,max(0,frames-at-HOP))
            chunk=stereo(handles["mixture"],min(at+HOP,frames),received,device)
            chunk=F.pad(chunk,(0,math.ceil(n/HOP)*HOP-received))[None]
            mix=stereo(handles["mixture"],at,n,device)
            estimates=[]
            for s,child in peers.items():
                out=child.render(chunk,states[s]);states[s]=out.state
                if not torch.equal(out.delayed_mixture[0,:,:n],mix):raise ArithmeticError("Streaming delay mismatch")
                estimates.append(out.deployed[0,0,:,:n])
            array=torch.stack(estimates).cpu().numpy()
            truth=np.stack([stereo(handles[s],at,n,"cpu").numpy() for s in fader.SOURCES]) if with_truth else None
            yield at,mix.cpu().numpy(),array,truth


def padded(x):
    return np.pad(x,[(0,0)]*(x.ndim-1)+[(0,(-x.shape[-1])%HOP)]) if x.shape[-1]%HOP else x


def field(wave):
    return np.square(wave,dtype=np.float64).sum(axis=(-1,-2))


def versions(parts,mix,corr):
    d,b,v=parts
    for correction in (None,*corr):
        drums=d if correction is None else d+correction
        bass=b if correction is None else b-correction
        yield np.stack((drums,bass,v,mix-((drums+bass)+v)))


def donors(plan,digest,out,tracks,peers,lib):
    folder=out/"donors";folder.mkdir(parents=True,exist_ok=True)
    inventory=[]
    for i,item in enumerate(plan["donors"]):
        allowed(plan);file=folder/f"{i:03}.json";archive=file.with_suffix(".npz")
        track=tracks[item["id"]];check_track(track,item)
        with record_lock(file.with_suffix(".lock")):
            if not file.is_file():
                media=verify_media(track,("mixture",))
                frames=min(track.effective_frames,plan["donor_frames"])
                engine=memory.KickMemory(lib);hits=0
                for _,_,parts,_ in blocks(track,peers,frames,False):
                    _,trace=engine.process(*padded(parts[:2]))
                    hits+=int(np.count_nonzero(trace&64))
                values=engine.examples()
                save(archive,{"profiles":values},binary=True);engine.close()
                save(file,dict(item=item,plan_sha256=digest,media=media,frames=frames,accepted=hits,count=len(values),sha256=sha(archive)))
            row=read(file)
            if row["item"]!=item or row["plan_sha256"]!=digest or not archive.is_file() or sha(archive)!=row["sha256"]:
                raise ValueError("Different donor record")
        inventory.append(dict(index=i,**row))
        print("donor",i+1,item["artist"],row["accepted"],flush=True)
    save(out/"donor-inventory.json",dict(plan_sha256=digest,records=inventory))


def choose_donor(plan,item,rows):
    available=[r for r in rows if r["count"]>0 and r["item"]["artist"]!=item["artist"] and
               r["item"]["root"]==plan["donor_corpus"][item["root"]]]
    if not available:raise ValueError("No admissible external kick for "+item["root"])
    return min(available,key=lambda r:rank(plan["seed"],item["id"],r["item"]["id"]))


def full_song(plan,track,item,peers,lib,external):
    engine=memory.KickMemory(lib,external);snapshots={}
    offsets={item["offsets"][0],item["offsets"][-1]}
    signal=np.zeros(4);errors=np.zeros((3,4));max_residual=np.zeros(3)
    stats=np.zeros(8,dtype=np.int64);samples=0;wet=np.zeros(2,dtype=np.int64);wet_energy=np.zeros(2)
    first_template=None
    for at,mix,parts,truth in blocks(track,peers,track.effective_frames,True):
        allowed(plan);n=mix.shape[-1];cuts=sorted({0,n,*[x-at for x in offsets if at<=x<at+n]})
        for lo,hi in zip(cuts,cuts[1:]):
            if at+lo in offsets:snapshots[at+lo]=engine.banks_only()
            portion=parts[...,lo:hi];corrections,trace=engine.process(*padded(portion[:2]))
            size=hi-lo;samples+=size;corrections=corrections[...,:size]
            if first_template is None and np.any(trace&64):
                first_template=at+lo+(int(np.flatnonzero(trace&64)[0])+1)*HOP
            stats+=np.array([np.count_nonzero(trace & (1<<k)) for k in range(8)])
            for k in range(2):
                mask=np.repeat((trace&(16<<k))!=0,HOP)[:size];wet[k]+=mask.sum()
                wet_energy[k]+=float(field(corrections[k]))
            target=truth[...,lo:hi];original=mix[...,lo:hi];signal+=field(target)
            for i,estimate in enumerate(versions(portion,original,corrections)):
                errors[i]+=field(estimate.astype("float64")-target)
                residual=np.max(np.abs(estimate.sum(axis=0,dtype="float64")-original))
                max_residual[i]=max(max_residual[i],residual)
    if samples!=track.effective_frames or set(snapshots)!=offsets or max(max_residual)>2e-6:
        raise ArithmeticError("Incomplete song, missing earlier state, or mixture nonconservation")
    song=dict(frames=samples,signal=signal.tolist(),errors=dict(zip(ROLES,errors.tolist())),max_residual=max_residual.tolist(),
        hops=math.ceil(samples/HOP),onsets=int(stats[0]),ambiguous_hops=int(stats[1]),matched_hops=stats[2:4].tolist(),
        wet_samples=wet.tolist(),correction_energy=wet_energy.tolist(),clean_hits=int(stats[6]),hops_with_memory=int(stats[7]),
        first_template_after_samples=first_template,foreign_commit_level_gap_db=engine.level_gap_db)
    engine.close()
    return song,snapshots


@torch.inference_mode()
def crop_estimates(peers,waves,warm):
    aligned=[]
    for child in peers.values():
        a=child.render(waves[...,:warm])
        b=child.render(F.pad(waves[...,warm:],(0,HOP)),a.state)
        delayed=torch.cat((a.delayed_mixture[...,HOP:],b.delayed_mixture),-1)
        if not torch.equal(delayed,waves):raise ArithmeticError("Crop delay mismatch")
        aligned.append(torch.cat((a.deployed[:,0,...,HOP:],b.deployed[:,0]),-1))
    return torch.stack(aligned,1).cpu().numpy()


def probes(plan,track,item,peers,snapshots):
    rows=[];warm=plan["warmup_samples"];device=next(peers.parameters()).device
    for at in (item["offsets"][0],item["offsets"][-1]):
        allowed(plan)
        src=read_audio(track,at,plan,{track.track_id})
        event=fader.find_event(src["bass"],src["drums"],warm)
        mix=src["mixture"].to(device);guards=torch.stack([src[s] for s in fader.SOURCES]).to(device)
        if event:
            pair,delta,_=fader.intervention(mix,guards[1],event)
            audio=torch.cat((pair,pair[:1],guards))
        else:
            audio=guards
        parts=crop_estimates(peers,audio,warm);mixes=audio.cpu().numpy()
        outputs=[[] for _ in ROLES];trace_rows=[]
        for index,part in enumerate(parts):
            # Only template history before the crop is inherited. All views receive identical banks.
            engine=snapshots[at].banks_only()
            correction,trace=engine.process(*part[:2]);engine.close()
            trace_rows.append([int(np.count_nonzero(trace[warm//HOP:] & bit)) for bit in (16,32)])
            for role,est in enumerate(versions(part[...,warm:],mixes[index,:,warm:],correction[...,warm:])):
                outputs[role].append(est)
        references=guards[...,warm:].cpu().numpy();observed={}
        for role,est in zip(ROLES,outputs):
            predictions=np.stack(est)
            error=[float(field(predictions[-4+i,i].astype("float64")-references[i])) for i in range(4)]
            null=fader.null_statistics(torch.from_numpy(predictions[:3]),audio[:3].cpu(),delta.cpu(),event,warm) if event else None
            observed[role]=dict(solo_errors=error,null=null)
        rows.append(dict(offset=at,event=event,signal=field(references).tolist(),outputs=observed,wet_view_hops=trace_rows))
        snapshots[at].close()
    return rows


@torch.inference_mode()
def score(plan,digest,out,panel,tracks,peers,lib):
    inventory=read(out/"donor-inventory.json");folder=out/panel;folder.mkdir(parents=True,exist_ok=True)
    if inventory["plan_sha256"]!=digest:raise ValueError("Changed donor plan")
    if panel=="development":
        ref=plan["valid"];v=data.load_manifest(ref["path"],expected_sha256=ref["sha256"],expected_split="valid",verify_audio_hashes=False)
        tracks={t.track_id:t for t in v.tracks}
    for i,item in enumerate(plan[panel]):
        allowed(plan);path=folder/f"{i:03}.json";donor=choose_donor(plan,item,inventory["records"])
        identity=dict(item=item,plan_sha256=digest,foreign_donor=donor["item"],donor_sha256=donor["sha256"],device="cuda:0")
        with record_lock(path.with_suffix(".lock")):
            if path.is_file():
                if any(read(path).get(k)!=v for k,v in identity.items()):raise ValueError("Different scored item")
            else:
                track=tracks[item["id"]];check_track(track,item);media=verify_media(track,("mixture",*fader.SOURCES))
                archive=out/"donors"/f"{donor['index']:03}.npz"
                if sha(archive)!=donor["sha256"]:raise ValueError("Changed donor template bytes")
                with np.load(archive,allow_pickle=False) as package:external=package["profiles"]
                song,snapshots=full_song(plan,track,item,peers,lib,external)
                crops=probes(plan,track,item,peers,snapshots)
                prior=plan["baseline_rows"][panel+"/"+path.name];old=read(prior["path"])
                if sha(prior["path"])!=prior["sha256"] or old["media_sha256"]!=media or old["song"]["frames"]!=song["frames"]:
                    raise ValueError("Different original song")
                np.testing.assert_allclose(song["errors"]["original"],old["song"]["errors"]["parent"],rtol=2e-10,atol=1e-8)
                np.testing.assert_allclose(song["signal"],old["song"]["signal"],rtol=2e-10,atol=1e-8)
                if [x["event"] for x in crops]!=[x["event"] for x in old["probes"]]:raise ValueError("Changed fader edits")
                save(path,identity|dict(song=song,probes=crops,media_sha256=media,baseline_sha256=prior["sha256"]))
        print(panel,i+1,item["artist"],flush=True)


def main():
    from . import kick_memory_report
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("donors","development","transfer","report"))
    cli.add_argument("--plan",type=Path,required=True);cli.add_argument("--sha256",required=True)
    cli.add_argument("--output",type=Path,required=True);cli.add_argument("--library",type=Path)
    args=cli.parse_args();p=read(args.plan)
    if sha(args.plan)!=args.sha256 or p["schema"]!="same-song-kick-memory-v1" or any(sha(f)!=h for f,h in (p["source_bindings"]|p["input_bindings"]).items()):
        raise ValueError("Changed plan, source or input")
    allowed(p)
    if args.stage=="report":
        kick_memory_report.report(p,args.sha256,args.output);return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"] or torch.cuda.device_count()!=1:
        raise RuntimeError("Registered assessment GPU unavailable")
    if args.library is None or sha(args.library)!=p["library_sha256"]:raise ValueError("Different native kick processor")
    configure(p["seed"],"cuda")
    if runtime("cuda")!=p["training_runtime"]:raise ValueError("Different registered numerical runtime")
    models=systems(p,"cuda");peers=fader.peer_models(models);lib=memory.library(args.library)
    if args.stage=="donors":donors(p,args.sha256,args.output,models[0],peers,lib)
    else:score(p,args.sha256,args.output,args.stage,models[0],peers,lib)
