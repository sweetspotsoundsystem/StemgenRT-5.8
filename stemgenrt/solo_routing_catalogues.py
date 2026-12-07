"""Revisit three complete artist cohorts with the transfer-qualified Bass routers."""
import argparse
from collections import Counter
import os
from pathlib import Path

import numpy as np
import torch

from . import conditioned_bass_confirmation as previous, drum_conditioned_report as metrics, drum_conditioned_training as audio
from . import fader_null, ni_stem_audio, solo_evidence as model, solo_evidence_training as training
from .bandwise_drum_blend import teacher_gain
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, record_lock, save, sha
from .recordpool_cascade_evaluation import summarize as commercial
from .vocal_symmetry_training import systems

SCHEMA="solo-routing-catalogues-v1"
PANELS=("curated","additional","external")


def interval(groups,seed,equal):
    if not equal:return commercial(groups,seed)
    result=previous.summarize(groups,seed)
    leaves={k:result["by_corpus"].get(k) for k in groups}
    info=dict(artists=result["artists"],by_stratum=leaves,mean=result["mean"],ci975=result["ci975"])
    if result["mean"] is None:return info|dict(ci95=[None,None])
    rng=np.random.default_rng(seed);samples=[]
    for k in sorted(groups):
        values=np.asarray(groups[k],dtype=np.float64)
        samples.append(values[rng.integers(len(values),size=(20000,len(values)))].mean(1))
    return info|dict(ci95=np.quantile(np.mean(samples,axis=0),[.025,.975]).tolist())


def parameters(p,device):
    ref=p["router"];prior=read(ref["plan_path"])
    if sha(ref["plan_path"])!=ref["plan_sha256"] or any(prior[k]!=p[k] for k in ("teacher","single_ball","peers")):
        raise ValueError("Unexpected upstream router")
    weights=model.load_weights(prior,ref["checkpoint_path"],ref["checkpoint_sha256"],ref["plan_sha256"],device)
    return teacher_gain(p,device),model.strict_strength(p,device),weights


def material(item,format_name):
    if format_name=="ni":
        media,frames=ni_stem_audio.decode(item["path"],item["source_sha256"],expected_frames=item["stream_frames"])
        if min(frames.values())!=item["frames"]:raise ValueError("Changed commercial recording")
        return media
    if format_name!="stems":raise ValueError("Unknown catalogue audio format")
    return previous.original_audio(item)


def score(p,digest,out,label):
    device=torch.device("cuda:0");peers=fader_null.peer_models(systems(p,"cuda"));args=parameters(p,device)
    panel=p["assessments"][label];folder=out/label;folder.mkdir(exist_ok=True)
    for i,item in enumerate(panel["songs"]):
        allowed(p);path=folder/f"{i:03}.json";identity=dict(item=item,panel=label,plan_sha256=digest,device=str(device))
        with record_lock(path.with_suffix(".lock")):
            if path.exists():
                prior=read(path)
                if any(prior[k]!=v for k,v in identity.items()):raise ValueError("Mismatched catalogue row")
                continue
            media=material(item,panel["format"])
            song,=training.measure(peers,media["mixture"][None],{k:media[k][None] for k in fader_null.SOURCES},
                0,*args,device,arms=p["candidates"])
            guards=[]
            for offset in item["offsets"]:
                allowed(p);length=p["warmup_samples"]+p["scored_samples"]
                batch,refs=audio.views({k:v[...,offset:offset+length] for k,v in media.items()},True)
                solo,absent=training.measure(peers,batch[1:],{k:v[1:] for k,v in refs.items()},
                    p["warmup_samples"],*args,device,arms=p["candidates"])
                guards.append(dict(offset=offset,solo=solo,absent=absent))
            save(path,identity|dict(song=song,guards=guards));del media,batch,refs
        print(label,i+1,item["artist"],flush=True)


def statistics(docs,arm,base,seed,equal):
    roots=sorted({d["item"]["root"] for d in docs});rows=[]
    for d in docs:
        vals=metrics.per_artist(d,arm,base);trio=[vals[k] for k in ("drums","bass","other")]
        vals["instruments"]=np.mean(trio).item() if None not in trio else None;rows.append((d["item"]["root"],vals))
    return {k:interval({tag:[v[k] for g,v in rows if g==tag and v[k] is not None] for tag in roots},seed,equal) for k in rows[0][1]}


def route_metrics(docs,arm,seed,equal):
    roots=sorted({d["item"]["root"] for d in docs});table={}
    for kind in ("ordinary","solo","absent"):
        evidence={k:{r:[] for r in roots} for k in ("duty","energy_fraction")}
        for d in docs:
            cells=[d["song"]] if kind=="ordinary" else [g[kind] for g in d["guards"]]
            values=np.sum([x["routing"][arm] for x in cells],axis=0)
            for i,key in ((0,"duty"),(2,"energy_fraction")):
                if values[i+1]>(1e-24 if i else 0):evidence[key][d["item"]["root"]].append(float(values[i]/values[i+1]))
        table[kind]={k:interval(v,seed,equal) for k,v in evidence.items()}
    return table


def decision(base,relative,label):
    def ge(table,key,th):return table[key]["mean"] is not None and table[key]["mean"]>=th
    bass=base["bass"]
    result=dict(bass=ge(base,"bass",.10) and bass["ci975"][0] is not None and bass["ci975"][0]>0,
                both_strata=all(v is not None and v>=0 for v in bass["by_stratum"].values()),
                other=ge(base,"other",0),instruments=ge(base,"instruments",0),solo=ge(base,"solo",-.10),absent=ge(base,"absent",-.10))
    if relative is not None:
        result["retain_bass"]=ge(relative,"bass",-.015 if label=="curated" else -.025)
        result["retain_other"]=ge(relative,"other",-.03)
        if label=="curated":result["recover_solo"]=ge(relative,"solo",.10)
    return result


def report(p,digest,out):
    panels,criteria,routing,files,coverage={},{},{},{},{}
    arms=("teacher","strict",*p["candidates"])
    pairs=[(a,"parent") for a in arms]+[(a,"teacher") for a in arms if a!="teacher"]+[(a,"strict") for a in p["candidates"]]
    for label in PANELS:
        spec=p["assessments"][label];docs=[]
        for i,item in enumerate(spec["songs"]):
            f=out/label/f"{i:03}.json";doc=read(f)
            if (doc["item"]!=item or doc["panel"]!=label or doc["device"]!="cuda:0" or doc["plan_sha256"]!=digest
                    or doc["song"]["frames"]!=item["frames"] or [g["offset"] for g in doc["guards"]]!=item["offsets"]):
                raise ValueError("Incomplete catalogue assessment")
            files[label+"/"+f.name]=sha(f);docs.append(doc)
        roots=dict(Counter(d["item"]["root"] for d in docs))
        if roots!=spec["coverage"] or len({d["item"]["artist"] for d in docs})!=len(docs):raise ValueError("Changed artist coverage")
        coverage[label]=dict(artists=len(docs),groups=roots,frames=sum(v["song"]["frames"] for v in docs))
        equal=spec["equal_corpus_weight"]
        panels[label]={a+"_vs_"+b:statistics(docs,a,b,p["seed"],equal) for a,b in pairs}
        routing[label]={a:route_metrics(docs,a,p["seed"],equal) for a in p["candidates"]}
        criteria[label]={a:decision(panels[label][a+"_vs_parent"],panels[label].get(a+"_vs_teacher"),label) for a in arms}
    confirmed={a:all(all(criteria[label][a].values()) for label in PANELS) for a in arms}
    save(out/"result.json",dict(plan_sha256=digest,files=files,panels=panels,coverage=coverage,routing=routing,criteria=criteria,confirmed=confirmed))
    print("Three catalogue comparisons",confirmed,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("stage",choices=("score","report"))
    cli.add_argument("--panel",choices=PANELS);cli.add_argument("--plan",required=True,type=Path);cli.add_argument("--sha256",required=True)
    cli.add_argument("--output",required=True,type=Path);a=cli.parse_args();p=read(a.plan)
    if (sha(a.plan)!=a.sha256 or p["schema"]!=SCHEMA or (a.stage=="score")!=(a.panel is not None)
            or any(sha(f)!=h for f,h in (p["source_bindings"]|p["input_bindings"]).items())):raise ValueError("Changed catalogue plan or sources")
    allowed(p);a.output.mkdir(parents=True,exist_ok=True)
    if a.stage=="report":report(p,a.sha256,a.output);return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError("Registered evaluation GPU unavailable")
    configure(p["seed"],"cuda")
    if runtime("cuda")!=p["training_runtime"]:raise ValueError("Changed research runtime")
    score(p,a.sha256,a.output,a.panel)


if __name__=="__main__":main()
