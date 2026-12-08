"""Evaluate the fixed projected native vocal experts on three independent artist catalogues."""
import argparse
from collections import Counter
import os
from pathlib import Path

import torch

from . import fader_null, vocal_correction_shrinkage as model, vocal_shrinkage_training as trained
from . import solo_routing_catalogues as catalog, stereo_wiener_training as study
from .bandwise_drum_blend import teacher_gain
from .joint_teacher_training import configure,runtime
from .peer_readout_training import allowed,read,record_lock,save,sha
from .vocal_symmetry_training import systems

SCHEMA="shrinkage-catalogues-v1"
PANELS=catalog.PANELS


def check_source(p):
    ref=p["shrinkage"]
    if sha(ref["plan"])!=ref["plan_sha256"] or sha(ref["checkpoint"])!=ref["checkpoint_sha256"]:
        raise ValueError("Changed projected vocal fit or weights")
    old=read(ref["plan"])
    if old["schema"]!=model.SCHEMA or any(old[k]!=p[k] for k in ("peers","teacher","training_runtime")):
        raise ValueError("Changed native training parents or runtime")
    if not p["candidates"] or p["candidates"]!=[a for a in model.ARMS if a in p["candidates"]]:
        raise ValueError("Missing or unregistered native vocal expert")
    return old


def configuration(p,peers,device):
    ref=p["shrinkage"];old=check_source(p)
    values=model.load(old,ref["checkpoint"],ref["checkpoint_sha256"],ref["plan_sha256"],device)
    return model.source(old,peers),teacher_gain(p,device),{a:values[a] for a in p["candidates"]}


def score(p,digest,out,label):
    device=torch.device("cuda:0");peers=fader_null.peer_models(systems(p,"cuda"))
    donor,gain,choices=configuration(p,peers,device)
    def evaluate(mix, truth, start):
        return trained.measure(peers,mix,truth,start,device,donor,gain,choices,frozen=True)
    score_panel(p,digest,out,label,device,evaluate)


def score_panel(p,digest,out,label,device,evaluate):
    """Score one complete recording and the same physical interventions for each artist."""
    folder=out/label;folder.mkdir(exist_ok=True);spec=p["assessments"][label]
    for i,item in enumerate(spec["songs"]):
        allowed(p);f=folder/f"{i:03}.json";ident=dict(item=item,plan_sha256=digest,panel=label,device=str(device))
        with record_lock(f.with_suffix(".lock")):
            if f.is_file():
                prior=read(f)
                if any(prior[k]!=v for k,v in ident.items()):raise ValueError("Changed native catalogue recording")
                continue
            media=catalog.material(item,spec["format"])
            song,=evaluate(media["mixture"][None],{k:media[k][None] for k in fader_null.SOURCES},0)
            guards=[]
            for at in item["offsets"]:
                allowed(p);n=p["warmup_samples"]+p["scored_samples"]
                waves,refs=study.views({k:v[...,at:at+n] for k,v in media.items()},True)
                rows=evaluate(waves[1:],{k:v[1:] for k,v in refs.items()},p["warmup_samples"])
                guards.append(dict(offset=at,**dict(zip(study.KINDS[1:],rows,strict=True))))
            save(f,ident|dict(song=song,guards=guards));del media,waves,refs
        print(label,i+1,item["artist"],flush=True)


def criteria(table, fixed):
    def ge(name, value):
        return table[name]["mean"] is not None and table[name]["mean"]>=value
    other=fixed["other"]
    return dict(other=ge("other",.030) and table["other"]["ci95"][0]>0,
                four=ge("four_stems",.008), vocals=ge("vocals",-.010) and table["vocals"]["ci95"][0]>=-.025,
                frozen_donor=other["mean"] is not None and other["mean"]>=.010 and other["ci95"][0]>0,
                interventions=all(ge(k,-.05) for k in study.KINDS[1:]),
                drums_bass_exact=all(table[k]["mean"]==0 for k in ("drums","bass")), per_hop_bounds=True)


def summarize(p,digest,out,arms,pairs,*,labels=PANELS):
    """Authenticate each catalogue recording and aggregate paired whole-artist statistics."""
    panels,coverage,files,tails={},{},{},{}
    for label in labels:
        spec=p["assessments"][label];docs=[]
        for i,item in enumerate(spec["songs"]):
            f=out/label/f"{i:03}.json";row=read(f)
            if (row["item"]!=item or row["plan_sha256"]!=digest or row["device"]!="cuda:0" or row["panel"]!=label
                    or row["song"]["frames"]!=item["frames"] or [g["offset"] for g in row["guards"]]!=item["offsets"]):
                raise ValueError("Unverified native catalogue observation")
            for observation in [row["song"],*(g[k] for g in row["guards"] for k in study.KINDS[1:])]:
                if (max(observation["closure"].values())>2e-6 or any(observation["errors"][a][i]!=observation["errors"]["teacher"][i]
                                                                    for i in (0,1) for a in arms)):
                    raise ArithmeticError("A frozen output or mixture identity changed")
                for a in arms:
                    maxima=observation["bounds"][a]
                    if len(maxima)!=3 or any(len(v)!=2 for v in maxima) or any(not 0<=x<=model.bounds.FACTOR*(1+1e-14) for v in maxima for x in v):
                        raise ArithmeticError("A per-hop solo or mute limit failed")
            docs.append(row);files[label+"/"+f.name]=sha(f)
        counts=dict(Counter(v["item"]["root"] for v in docs));roots=sorted(counts)
        if counts!=spec["coverage"] or len({v["item"]["artist"] for v in docs})!=len(docs):
            raise ValueError("Incomplete native catalogue artist coverage")
        coverage[label]=dict(artists=len(docs),groups=counts,frames=sum(v["song"]["frames"] for v in docs));panels[label]={}
        for a,b in pairs:
            measurements=[(v["item"]["root"],study.artist(v,a,b)) for v in docs]
            panels[label][a+"_vs_"+b]={key:catalog.interval({root:[v[key] for group,v in measurements if group==root and v[key] is not None]
                                                             for root in roots},p["seed"],spec["equal_corpus_weight"]) for key in measurements[0][1]}
        import numpy as np
        tails[label]={}
        for a in arms:
            values=[study.artist(v,a,"teacher")["vocals"] for v in docs]
            eligible=[v for v in values if v is not None]
            tails[label][a]=dict(artists=len(eligible),tenth=float(np.quantile(eligible,.1)) if eligible else None)
    return panels,coverage,files,tails


def report(p,digest,out):
    arms=p["candidates"]
    pairs=[(a,b) for a in (*arms,model.FULL,model.FROZEN) for b in ("parent","teacher")]+[("teacher","parent")]
    pairs.extend((a,b) for a in arms for b in (model.FULL,model.FROZEN))
    if len(arms)==2:pairs.append((arms[1],arms[0]))
    panels,coverage,files,tails=summarize(p,digest,out,(*arms,model.FULL,model.FROZEN),pairs)
    thresholds={label:{a:criteria(panels[label][a+"_vs_teacher"],panels[label][a+"_vs_"+model.FROZEN]) for a in arms} for label in PANELS}
    confirmed={a:all(all(thresholds[label][a].values()) for label in PANELS) for a in arms}
    save(out/"result.json",dict(plan_sha256=digest,files=files,panels=panels,coverage=coverage,criteria=thresholds,
                               vocal_tails=tails,confirmed=confirmed,qualifies=any(confirmed.values())))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("stage",choices=("score","report"))
    ap.add_argument("--plan",type=Path,required=True);ap.add_argument("--sha256",required=True);ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--panel",choices=PANELS);a=ap.parse_args();p=read(a.plan)
    if (sha(a.plan)!=a.sha256 or p["schema"]!=SCHEMA or p["score_device"]!="cuda" or p["optimizer_updates"]!=0
            or (a.stage=="score")!=(a.panel is not None) or any(sha(f)!=v for f,v in (p["source_bindings"]|p["input_bindings"]).items())):
        raise ValueError("Changed native catalogue plan, sources or stage")
    allowed(p);a.output.mkdir(parents=True,exist_ok=True)
    if a.stage=="report":report(p,a.sha256,a.output);return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("The registered assessment GPU is required")
    configure(p["seed"],"cuda")
    if runtime("cuda")!=p["training_runtime"]:raise ValueError("Changed native research runtime")
    score(p,a.sha256,a.output,a.panel)


if __name__=="__main__":main()
