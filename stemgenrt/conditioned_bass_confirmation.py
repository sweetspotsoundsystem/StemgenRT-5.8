"""Confirm frozen Bass candidates on complete recordings from two separate test catalogues."""
import argparse
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from . import drum_conditioned_bass as cascade
from . import drum_conditioned_report as metrics
from . import drum_conditioned_training as training
from . import fader_null
from . import single_pass_bass as student
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, record_lock, save, sha
from .vocal_symmetry_training import systems


def select_candidates(two_pass, one_pass):
    """Apply the frozen transfer decision before reading a confirmation recording."""
    selected=[]
    if two_pass["qualifies"]:
        selected.append("second_pass")
    arms=one_pass["qualified_arms"]
    if arms["distilled"] and (not arms["supervised"] or one_pass["teacher_benefit"]):
        selected.append("distilled")
    elif arms["supervised"]:
        selected.append("supervised")
    return selected


def coefficients(plan,device):
    result={}
    for name,item in plan["candidates"].items():
        p=read(item["plan_path"])
        if sha(item["plan_path"])!=item["plan_sha256"] or p["peers"]!=plan["peers"]:
            raise ValueError("Unexpected confirmation model or parent")
        if name=="second_pass":
            weights=cascade.calibrated(p,item["checkpoint_path"],item["checkpoint_sha256"],device,plan_sha256=item["plan_sha256"])
        else:
            weights=student.load_weights(p,item["checkpoint_path"],item["checkpoint_sha256"],item["plan_sha256"],device)
        result[name]=weights[name]
    return result


def original_audio(row):
    media={};frames=row["frames"]
    for stem in ("mixture",*fader_null.SOURCES):
        item=row["files"][stem]
        if sha(item["path"])!=item["sha256"]:
            raise ValueError("Confirmation recording bytes changed")
        with sf.SoundFile(item["path"]) as source:
            if source.channels!=2 or source.samplerate!=44100 or len(source)!=item["frames"] or len(source)<frames:
                raise ValueError("Unexpected original recording geometry")
            media[stem]=torch.from_numpy(np.ascontiguousarray(source.read(frames,dtype="float32",always_2d=True).T))
    return media


@torch.inference_mode()
def measure(net,mix,truth,start,weights,device):
    if "second_pass" in weights:
        b,d,v,deltas=cascade.outputs(net,mix,device)
        direction=deltas["second_pass"];del deltas
    else:
        d,b,v=[cascade.stream(net[s],mix,device) for s in ("drums","bass","vocals")]
        direction=None
    lightweight=next((key for key in student.ARMS if key in weights),None)
    block=student.BLOCK if lightweight else cascade.BLOCK
    batch=len(mix);n=mix.shape[-1]
    signal=torch.zeros(batch,4,device=device,dtype=torch.float64)
    power=signal[:,0].clone()
    errors={key:torch.zeros_like(signal) for key in ("parent",*weights)};closure={k:0. for k in errors}
    stream=student.blocks(mix,b,d,device) if lightweight else ((left,None) for left in range(0,n,block))
    for left,features in stream:
        stop=min(left+block,n);first=max(left,start)
        if first>=stop:continue
        sl=slice(first,stop)
        m,bs,dr,vo=[wave[...,sl].to(device) for wave in (mix,b,d,v)]
        ref=torch.stack([truth[k][...,sl].to(device) for k in fader_null.SOURCES],1).double()
        signal+=ref.square().sum((2,3));power+=m.double().square().sum((1,2))
        basses={"parent":bs}
        if direction is not None:
            basses["second_pass"]=bs+weights["second_pass"].float()*direction[...,sl].to(device)
        if lightweight:
            basses[lightweight]=bs+torch.einsum("bcft,f->bct",features[...,first-left:],weights[lightweight].float())
        for key,estimate in basses.items():
            other=m-((dr+estimate)+vo)
            pred=torch.stack((dr,estimate,vo,other),1).double()
            errors[key]+=(pred-ref).square().sum((2,3))
            closure[key]=max(closure[key],float((pred.sum(1)-m).abs().max()))
    if max(closure.values())>2e-6:raise ArithmeticError("Confirmation stems do not sum to the physical mixture")
    return [dict(frames=n-start,signal=signal[i].tolist(),mix_energy=float(power[i]),
                 errors={k:v[i].tolist() for k,v in errors.items()},closure=closure) for i in range(batch)]


def score(plan,digest,out):
    device=torch.device("cuda:0")
    net=fader_null.peer_models(systems(plan,"cuda"));weights=coefficients(plan,device)
    folder=out/"songs";folder.mkdir(parents=True,exist_ok=True)
    for index,item in enumerate(plan["songs"]):
        allowed(plan);file=folder/f"{index:03}.json"
        identity=dict(item=item,plan_sha256=digest,device=str(device))
        with record_lock(file.with_suffix(".lock")):
            if file.is_file():
                if any(read(file)[k]!=v for k,v in identity.items()):raise ValueError("Confirmation row differs from the frozen plan")
                continue
            media=original_audio(item)
            song,=measure(net,media["mixture"][None],{s:media[s][None] for s in fader_null.SOURCES},0,weights,device)
            guards=[]
            for start in item["offsets"]:
                allowed(plan);n=plan["warmup_samples"]+plan["scored_samples"]
                local={k:v[...,start:start+n] for k,v in media.items()}
                mixes,refs=training.views(local,True)
                solo,absent=measure(net,mixes[1:],{k:v[1:] for k,v in refs.items()},plan["warmup_samples"],weights,device)
                guards.append(dict(offset=start,solo=solo,absent=absent))
            save(file,identity|dict(song=song,guards=guards))
            del media,mixes,refs,local
        print("confirmation",index+1,item["root"],item["artist"],item["frames"],flush=True)


def summarize(groups,seed):
    labels=sorted(groups)
    if any(len(groups[k])==0 for k in labels):
        return dict(mean=None,ci975=[None,None],by_corpus={},artists={k:len(groups[k]) for k in labels})
    rng=np.random.default_rng(seed);samples=[];means={};counts={}
    for k in labels:
        values=np.asarray(groups[k],dtype=np.float64);counts[k]=len(values);means[k]=float(values.mean())
        samples.append(values[rng.integers(len(values),size=(20000,len(values)))].mean(1))
    return dict(mean=float(np.mean(list(means.values()))),ci975=np.quantile(np.mean(samples,axis=0),[.0125,.9875]).tolist(),
                by_corpus=means,artists=counts)


def decision(table):
    def at_least(k,t):
        return table[k]["mean"] is not None and table[k]["mean"]>=t
    bass=table["bass"];lo=bass["ci975"][0]
    return dict(full_bass=at_least("bass",.10) and lo is not None and lo>0,
                both_corpora=bool(bass["by_corpus"]) and min(bass["by_corpus"].values())>=0,
                other=at_least("other",0),four_stems=at_least("four_stems",0),
                isolated=at_least("solo",-.10),absent=at_least("absent",-.10))


def report(plan,digest,out):
    docs=[];files={}
    for i,item in enumerate(plan["songs"]):
        f=out/"songs"/f"{i:03}.json";doc=read(f)
        if doc["plan_sha256"]!=digest or doc["item"]!=item or doc["device"]!="cuda:0" or doc["song"]["frames"]!=item["frames"]:
            raise ValueError("Incomplete test catalogue")
        files[f.name]=sha(f);docs.append(doc)
    if len({d["item"]["artist"] for d in docs})!=len(docs):raise ValueError("Duplicate confirmation artist")
    panels={};checks={}
    for candidate in plan["candidates"]:
        values=[(r["item"]["root"],metrics.per_artist(r,candidate,"parent")) for r in docs]
        groups=sorted({root for root,_ in values})
        table={}
        for key in values[0][1]:
            table[key]=summarize({root:[v[key] for label,v in values if label==root and v[key] is not None] for root in groups},plan["seed"])
        panels[candidate]=table;checks[candidate]=decision(table)
    save(out/"result.json",dict(plan_sha256=digest,panels=panels,criteria=checks,confirmed={k:all(v.values()) for k,v in checks.items()},
        coverage={root:sum(d["item"]["root"]==root for d in docs) for root in groups},frames=sum(d["song"]["frames"] for d in docs),files=files))
    print("Confirmation decisions",{k:all(v.values()) for k,v in checks.items()},flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("stage",choices=("score","report"))
    cli.add_argument("--plan",type=Path,required=True);cli.add_argument("--sha256",required=True);cli.add_argument("--output",type=Path,required=True)
    a=cli.parse_args();p=read(a.plan)
    if sha(a.plan)!=a.sha256 or p["schema"]!="conditioned-bass-confirmation-v1" or any(sha(f)!=h for f,h in (p["source_bindings"]|p["input_bindings"]).items()):
        raise ValueError("Changed confirmation plan, inputs or source")
    allowed(p);a.output.mkdir(parents=True,exist_ok=True)
    if a.stage=="report":report(p,a.sha256,a.output);return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("The registered confirmation GPU is unavailable")
    configure(p["seed"],"cuda")
    if runtime("cuda")!=p["training_runtime"]:raise ValueError("The registered runtime changed")
    score(p,a.sha256,a.output)

if __name__=="__main__":main()
