"""Render real fader edits, collect their nulls and export one representative listening example."""
import os,sys
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from stemgenrt.fader_null import find_event,intervention,render,peer_models,null_statistics,summary
from stemgenrt.peer_readout_training import read,sha
from stemgenrt.joint_teacher_training import configure,runtime
from stemgenrt.joint_residual_training import read_audio,check_track
from stemgenrt.peer_readout_training import allowed,record_lock,save
from stemgenrt.vocal_symmetry_training import systems


@torch.inference_mode()
def one(p,peers,tracks,item,addr,seen,pack=False):
    track=tracks[addr["id"]];check_track(track,dict(addr,root=item["root"]))
    media=read_audio(track,addr["offset"],p,seen);warm=p["warmup_samples"]
    ev=find_event(media["bass"],media["drums"],warm)
    if ev is None:return dict(address=addr,event=None)
    m=media["mixture"].cuda();b=media["bass"].cuda()
    pair,target,gain=intervention(m,b,ev)
    waves=torch.cat((pair,pair[:1]),dim=0)
    out=render(peers,waves,warm)
    info=null_statistics(out,waves,target,ev,warm)
    assert torch.equal(waves[0,:,:ev["start"]],waves[1,:,:ev["start"]])
    if pack:return waves,target,out,info,ev
    return dict(address=addr,event=ev,common_gain=float(gain),**info)


def listening(folder,p,peers,tracks,item,addr,seen,expected,digest):
    pair,target,out,info,ev=one(p,peers,tracks,item,addr,seen,True)
    assert info["error_energy"]==expected["error_energy"]
    w=p["warmup_samples"];start=max(w,ev["start"]-11025);end=min(pair.shape[-1],ev["end"]+22050)
    slice_=slice(start-w,end-w)
    diff=(out[1]-out[0]).detach().cpu().numpy()[...,slice_]
    change=target[:,start:end].cpu().numpy()
    clips=[pair[i,:,start:end].cpu().numpy() for i in (0,1)]+[change,diff[1],diff[0],diff[2],diff[3]]
    labels=["original_mix","bass_up_3db_mix","ideal_bass_change","actual_bass_change","drums_null","vocals_null","other_null"]
    folder.mkdir(exist_ok=True)
    monitor=min(64.,.87/max(float(np.max(np.abs(z))) for z in clips[2:]))
    pause=np.zeros((2,11025),np.float32);parts=[];cues=[]
    at=0
    for i,(label,clip) in enumerate(zip(labels,clips,strict=True)):
        gain=1. if i<2 else monitor
        data=np.asarray(clip*gain,dtype=np.float32)
        sf.write(folder/(label+".wav"),data.T,44100,subtype="FLOAT")
        cues.append(dict(name=label,start_seconds=at/44100,duration_seconds=data.shape[-1]/44100,monitor_gain=gain))
        parts.extend((data,pause));at+=data.shape[-1]+pause.shape[-1]
    sf.write(folder/"bass-fader-null.wav",np.concatenate(parts[:-1],axis=-1).T,44100,subtype="PCM_24")
    files={f.name:sha(f) for f in folder.glob("*.wav")}
    save(folder/"cues.json",dict(plan_sha256=digest,artist=item["artist"],track=addr["name"],source_offset=addr["offset"],event=ev,
         context_start_sample=addr["offset"]+start,example_selection="closest to median event-level Drums leakage ratio",
         difference_monitor_gain=monitor,cues=cues,files=files))


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan",type=Path,required=True)
    parser.add_argument("--sha256",required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    directory=args.output;digest=args.sha256;p=read(args.plan)
    if sha(args.plan)!=digest or any(sha(f)!=h for f,h in (p["source_bindings"]|p["input_bindings"]).items()):
        raise ValueError("Changed fader screen, audio, or research source")
    (directory/"records").mkdir(exist_ok=True,parents=True)
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==p["gpu_uuid"] and torch.cuda.device_count()==1
    configure(p["seed"],"cuda");assert runtime("cuda")==p["training_runtime"]
    allowed(p);models=systems(p,"cuda");tracks=models[0];peers=peer_models(models)
    rows=[];events=[];seen=set();files={}
    for i,item in enumerate(p["panel"]):
        allowed(p);f=directory/"records"/f"{i:03}.json"
        with record_lock(f.with_suffix(".lock")):
            if f.exists():
                doc=read(f);assert doc["item"]==item and doc["plan_sha256"]==digest
            else:
                clips=[]
                for addr in item["clips"]:
                    allowed(p);clips.append(one(p,peers,tracks,item,addr,seen))
                doc=dict(item=item,plan_sha256=digest,device="cuda:0",clips=clips);save(f,doc)
        files[f.name]=sha(f);m=summary(doc["clips"])
        if m:rows.append(dict(m,artist=item["artist"],root=item["root"]))
        for clip in doc["clips"]:
            if clip["event"] is not None:events.append((clip["response_energy"][0]/clip["target_energy"],item,clip))
        print(i+1,item["artist"],m["events"] if m else 0,flush=True)
    assert events
    roots=sorted({r["root"] for r in rows});rng=np.random.default_rng(p["seed"])
    def values(row):
        return [row["wrong_db"],*[10*np.log10(max(1e-24,z)) for z in row["per_stem_error_ratio"]],row["bass_transfer"]]
    est=[];boot=[]
    for root in roots:
        v=np.array([values(r) for r in rows if r["root"]==root])
        est.append(v.mean(0));boot.append(v[rng.integers(len(v),size=(20000,len(v)))].mean(1))
    means=np.mean(est,axis=0);ci=np.quantile(np.mean(boot,axis=0),[.025,.975],axis=0)
    target=np.median([a for a,_,_ in events])
    _,item,ex=min(events,key=lambda row:abs(row[0]-target))
    listening(directory/"listening",p,peers,tracks,item,ex["address"],seen,ex,digest)
    result=dict(plan_sha256=digest,files=files,screened_clips=sum(len(x["clips"]) for x in p["panel"]),
        eligible_events=len(events),active_artists=len(rows),counts={k:sum(s["root"]==k for s in rows) for k in roots},
        metrics=["combined_wrong_stems_db","drums_leak_db","bass_delta_error_db","vocals_leak_db","other_leak_db","bass_transfer"],
        means=means.tolist(),ci95=ci.tolist(),artist_rows=rows,sham_max=max(x["sham_max"] for _,_,x in events),
        prefix_max=max(x["common_prefix_max"] for _,_,x in events),accounting_max=max(x["conservation_max"] for _,_,x in events),
        listening_cues_sha256=sha(directory/"listening/cues.json"))
    save(directory/"result.json",result)
    print(result["eligible_events"],result["counts"],means.tolist(),ci[:,0].tolist(),flush=True)

if __name__=="__main__":main()
