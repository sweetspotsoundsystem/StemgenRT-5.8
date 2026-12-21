"""Evaluate frozen stereo and dual-mono models on the same independent recordings."""
import argparse
import os
from pathlib import Path

import torch

from . import conditioned_bass_confirmation as previous, fader_null, reciprocal_stems as reciprocal, reciprocal_training as training
from .bandwise_drum_blend import teacher_gain
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, record_lock, save, sha
from .vocal_symmetry_training import systems

CONDITIONS = ("stereo", "mono")
SCHEMA = "reciprocal-stereo-mono-v1"


def channels(stereo, condition):
    if condition == "stereo":
        return stereo
    if condition != "mono" or stereo.ndim != 2 or stereo.shape[0] != 2:
        raise ValueError("Expected a stereo recording and a registered channel condition")
    return stereo.mean(0, keepdim=True).expand(2, -1).contiguous()


def confirm_drums(table):
    def above(key, threshold):
        return table[key]["mean"] is not None and table[key]["mean"] >= threshold
    drum = table["drums"]
    return dict(drums=above("drums", .10) and drum["ci975"][0]>0,
                both_corpora=bool(drum["by_corpus"]) and min(drum["by_corpus"].values()) >= 0,
                four=above("four_stems", .03), bass=above("bass", -.02), other=above("other", -.03),
                **{key:above(key,-.10) for key in reciprocal.KINDS[1:]})


def coefficients(p, device):
    ref = p["reciprocal"]
    prior = read(ref["plan_path"])
    if sha(ref["plan_path"]) != ref["plan_sha256"] or prior["peers"] != p["peers"] or prior["teacher"] != p["teacher"]:
        raise ValueError("Changed reciprocal lineage")
    weights = reciprocal.load_weights(prior,ref["checkpoint_path"],ref["checkpoint_sha256"],ref["plan_sha256"],device)
    return teacher_gain(p,device), {k:weights[k] for k in p["candidates"]}


def measure(net,mixes,refs,start,gain,weights,device):
    if weights:
        return training.measure(net,mixes,refs,start,gain,device,weights)
    rows=previous.measure(net,mixes,refs,start,{"second_pass":torch.tensor(gain,dtype=torch.float64,device=device)},device)
    for row in rows:
        for name in ("errors","closure"):
            row[name]={("teacher" if key=="second_pass" else key): value for key,value in row[name].items()}
    return rows


def score(p,digest,out):
    device=torch.device("cuda:0")
    peers=fader_null.peer_models(systems(p,device))
    gain,weights=coefficients(p,device)
    for condition in CONDITIONS:
        folder=out/condition
        folder.mkdir(parents=True,exist_ok=True)
        for i,item in enumerate(p["songs"]):
            allowed(p)
            f=folder/f"{i:03}.json"
            identity=dict(plan_sha256=digest,item=item,condition=condition,device=str(device))
            with record_lock(f.with_suffix(".lock")):
                if f.is_file():
                    if any(read(f)[k]!=v for k,v in identity.items()):
                        raise ValueError("Changed completed recording")
                    continue
                media={k:channels(v,condition) for k,v in previous.original_audio(item).items()}
                song,=measure(peers,media["mixture"][None],{k:media[k][None] for k in fader_null.SOURCES},0,gain,weights,device)
                guards=[]
                for at in item["offsets"]:
                    allowed(p)
                    n=p["warmup_samples"]+p["scored_samples"]
                    mixes,refs=training.views({k:v[...,at:at+n] for k,v in media.items()},True)
                    rows=measure(peers,mixes[1:],{k:v[1:] for k,v in refs.items()},p["warmup_samples"],gain,weights,device)
                    guards.append(dict(offset=at,**dict(zip(reciprocal.KINDS[1:],rows,strict=True))))
                save(f,identity|dict(song=song,guards=guards))
                del media,mixes,refs
            print(condition,i+1,item["artist"],flush=True)


def aggregate(rows,seed):
    roots=sorted({root for root,_ in rows})
    return {key:previous.summarize({root:[r[key] for label,r in rows if label==root and r[key] is not None] for root in roots},seed)
            for key in rows[0][1]}


def report(p,digest,out):
    files,groups,panels,frames={},{},{},{}
    for condition in CONDITIONS:
        docs=[]
        for i,item in enumerate(p["songs"]):
            f=out/condition/f"{i:03}.json"
            doc=read(f)
            if doc["plan_sha256"]!=digest or doc["condition"]!=condition or doc["item"]!=item or doc["device"]!="cuda:0":
                raise ValueError("Invalid full-song evidence")
            files[condition+"/"+f.name]=sha(f)
            docs.append(doc)
        pairs=[("teacher","parent"),*[(arm,"teacher") for arm in p["candidates"]]]
        groups[condition]={a+"_vs_"+b:[(r["item"]["root"],training.artist_metrics(r,a,b)) for r in docs] for a,b in pairs}
        panels[condition]={pair:aggregate(rows,p["seed"]) for pair,rows in groups[condition].items()}
        frames[condition]=sum(r["song"]["frames"] for r in docs)
    interactions={}
    for pair,rows in groups["mono"].items():
        differences=[]
        for (root,mono),(original,stereo) in zip(rows,groups["stereo"][pair],strict=True):
            if root!=original:
                raise ValueError("Unpaired channel comparisons")
            differences.append((root,{k:mono[k]-stereo[k] if mono[k] is not None and stereo[k] is not None else None for k in mono}))
        interactions[pair]=aggregate(differences,p["seed"])
    old=read(p["original_confirmation"]["result_path"])["panels"]["second_pass"]
    new=panels["stereo"]["teacher_vs_parent"]
    drift={k:abs(new[k]["mean"]-old[k]["mean"]) for k in ("bass","other","four_stems","solo","absent")}
    if max(drift.values())>.002:
        raise ArithmeticError("Stereo benchmark differs from the previous teacher evidence")
    mono_checks=previous.decision(panels["mono"]["teacher_vs_parent"])
    reciprocal_checks={arm:{fmt:confirm_drums(panels[fmt][arm+"_vs_teacher"]) for fmt in CONDITIONS} for arm in p["candidates"]}
    save(out/"result.json",dict(plan_sha256=digest,files=files,panels=panels,mono_minus_stereo=interactions,frames=frames,
            coverage={k:sum(s["root"]==k for s in p["songs"]) for k in sorted({s["root"] for s in p["songs"]})},
            stereo_drift_db=drift,mono_teacher_criteria=mono_checks,mono_teacher_confirmed=all(mono_checks.values()),
            criteria=reciprocal_checks,confirmed={arm:all(all(v.values()) for v in results.values()) for arm,results in reciprocal_checks.items()}))
    print("Mono teacher",all(mono_checks.values()),"reciprocal",reciprocal_checks,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("score","report"))
    cli.add_argument("--plan",type=Path,required=True)
    cli.add_argument("--sha256",required=True)
    cli.add_argument("--output",type=Path,required=True)
    a=cli.parse_args()
    p=read(a.plan)
    if sha(a.plan)!=a.sha256 or p["schema"]!=SCHEMA or any(sha(f)!=v for f,v in (p["source_bindings"]|p["input_bindings"]).items()):
        raise ValueError("Changed paired confirmation inputs or plan")
    allowed(p)
    a.output.mkdir(exist_ok=True,parents=True)
    if a.stage=="report":
        report(p,a.sha256,a.output)
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("Registered GPU unavailable")
    configure(p["seed"],"cuda")
    if runtime("cuda")!=p["training_runtime"]:
        raise ValueError("Changed registered runtime")
    score(p,a.sha256,a.output)


if __name__=="__main__":
    main()
