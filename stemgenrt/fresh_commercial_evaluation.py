"""Evaluate registered Bass models on additional RecordPool artists from the original NI containers."""
import argparse
import math
import os
from pathlib import Path

import numpy as np
import torch

from . import drum_conditioned_report, drum_conditioned_training, fader_null, hopwise_solo_bass
from . import hopwise_solo_training, ni_stem_audio
from .bandwise_drum_blend import teacher_gain
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, record_lock, save, sha
from .recordpool_cascade_evaluation import summarize
from .vocal_symmetry_training import systems

SCHEMA = "fresh-commercial-bass-v1"
GROUPS = ("instrumental","vocal_rich")
METRICS = (*fader_null.SOURCES,"four_stems","solo","absent","instruments")


def coefficients(p, device):
    ref = p["projected_model"]
    upstream = read(ref["plan_path"])
    if (sha(ref["plan_path"])!=ref["plan_sha256"] or p["teacher"]!=upstream["teacher"] or p["peers"]!=upstream["peers"]):
        raise ValueError("Changed upstream model identity")
    weights = hopwise_solo_bass.load_weights(upstream,ref["checkpoint_path"],ref["checkpoint_sha256"],ref["plan_sha256"],device)
    return teacher_gain(p,device), {arm:(arm,float(weights[arm])) for arm in p["candidates"]}


def reconstruction(audio):
    mix_energy, error = 0., 0.
    for left in range(0,audio["mixture"].shape[-1],131072):
        sl = slice(left,left+131072)
        mix = audio["mixture"][...,sl].double()
        total = sum(audio[k][...,sl].double() for k in fader_null.SOURCES)
        mix_energy += float(mix.square().sum())
        error += float((mix-total).square().sum())
    return dict(mix_energy=mix_energy,error=error,snr_db=10*math.log10(max(mix_energy,1e-24)/max(error,1e-24)))


def score(p, digest, out):
    device = torch.device("cuda:0")
    peers = fader_null.peer_models(systems(p,"cuda"))
    gain,settings = coefficients(p,device)
    folder = out/"songs"
    folder.mkdir(exist_ok=True)
    for i,item in enumerate(p["songs"]):
        allowed(p)
        f = folder/f"{i:03}.json"
        identity = dict(item=item,plan_sha256=digest,device=str(device))
        with record_lock(f.with_suffix(".lock")):
            if f.exists():
                prior = read(f)
                if any(prior[k]!=v for k,v in identity.items()):
                    raise ValueError("Mismatched saved commercial recording")
                continue
            audio,lengths = ni_stem_audio.decode(item["path"],item["source_sha256"],expected_frames=item["stream_frames"])
            if min(lengths.values())!=item["frames"]:
                raise ValueError("Changed physical sample count")
            meta = reconstruction(audio)
            truth = {s:audio[s][None] for s in fader_null.SOURCES}
            song, = hopwise_solo_training.measure(peers,audio["mixture"][None],truth,0,gain,settings,device)
            guards = []
            for offset in item["offsets"]:
                allowed(p)
                n = p["warmup_samples"]+p["scored_samples"]
                batch,refs = drum_conditioned_training.views({s:v[...,offset:offset+n] for s,v in audio.items()},True)
                solo,absent = hopwise_solo_training.measure(peers,batch[1:],{s:v[1:] for s,v in refs.items()},
                                                           p["warmup_samples"],gain,settings,device)
                guards.append(dict(offset=offset,solo=solo,absent=absent))
            save(f,identity|dict(song=song,guards=guards,reconstruction=meta))
            del audio,truth,batch,refs
        print("scored",i+1,item["root"],item["id"],flush=True)


def table(docs, arm, base, seed):
    groups = {k:{tag:[] for tag in GROUPS} for k in METRICS}
    for doc in docs:
        values = drum_conditioned_report.per_artist(doc,arm,base)
        trio = [values[k] for k in ("drums","bass","other")]
        values["instruments"] = float(np.mean(trio)) if None not in trio else None
        for k,value in values.items():
            if value is not None:
                groups[k][doc["item"]["root"]].append(value)
    return {key:summarize(vals,seed) for key,vals in groups.items()}


def decision(stats, relative=None):
    def ge(key,threshold):
        return stats[key]["mean"] is not None and stats[key]["mean"]>=threshold
    primary = stats["bass"]
    lower = primary["ci975"][0]
    guards = dict(bass=ge("bass",.10) and lower is not None and lower>0,
                  both_strata=all(v is not None and v>=0 for v in primary["by_stratum"].values()),
                  other=ge("other",0),instruments=ge("instruments",0),solo=ge("solo",-.10),absent=ge("absent",-.10))
    if relative is not None:
        guards["retention"] = relative["bass"]["mean"] is not None and relative["bass"]["mean"]>=-.04
        guards["projected_solo"] = ge("solo",-.055)
    return guards


def report(p, digest, out):
    docs,files = [],{}
    for i,item in enumerate(p["songs"]):
        path = out/"songs"/f"{i:03}.json"
        row = read(path)
        if (row["item"]!=item or row["plan_sha256"]!=digest or row["device"]!="cuda:0" or row["song"]["frames"]!=item["frames"]
                or [g["offset"] for g in row["guards"]]!=item["offsets"]):
            raise ValueError("Incomplete registered song")
        files[path.name] = sha(path)
        docs.append(row)
    coverage = {g:sum(d["item"]["root"]==g for d in docs) for g in GROUPS}
    if coverage!=p["coverage"] or len({d["item"]["artist"] for d in docs})!=len(docs):
        raise ValueError("Unexpected commercial artist panel")
    pairs = [("teacher","parent")]+[(k,ref) for k in p["candidates"] for ref in ("parent","teacher")]
    subset = [d for d in docs if d["reconstruction"]["snr_db"]>=20]
    panels = {name:{a+"_vs_"+b:table(items,a,b,p["seed"]) for a,b in pairs}
              for name,items in (("complete",docs),("reconstruction_20db",subset))}
    complete = panels["complete"]
    checks = {"teacher":decision(complete["teacher_vs_parent"])}
    for arm in p["candidates"]:
        checks[arm] = decision(complete[arm+"_vs_parent"],complete[arm+"_vs_teacher"])
    snr = np.array([d["reconstruction"]["snr_db"] for d in docs])
    decision_flags = {k:all(v.values()) for k,v in checks.items()}
    save(out/"result.json",dict(plan_sha256=digest,files=files,panels=panels,criteria=checks,confirmed=decision_flags,
        coverage=coverage,subset_coverage={g:sum(d["item"]["root"]==g for d in subset) for g in GROUPS},
        frames=sum(d["song"]["frames"] for d in docs),reconstruction_snr_db=dict(minimum=float(snr.min()),
        median=float(np.median(snr)),maximum=float(snr.max())),max_trailing_samples=max(max(s["stream_frames"].values())-s["frames"] for s in p["songs"])))
    print("Fresh commercial assessment",decision_flags,flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("score","report"))
    cli.add_argument("--plan",type=Path,required=True)
    cli.add_argument("--sha256",required=True)
    cli.add_argument("--output",type=Path,required=True)
    args = cli.parse_args()
    p = read(args.plan)
    if (sha(args.plan)!=args.sha256 or p["schema"]!=SCHEMA
            or any(sha(f)!=h for f,h in (p["source_bindings"]|p["input_bindings"]).items())):
        raise ValueError("Changed independent artist evaluation plan, source or models")
    allowed(p)
    args.output.mkdir(parents=True,exist_ok=True)
    if args.stage=="report":
        report(p,args.sha256,args.output)
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("The registered scoring GPU is unavailable")
    configure(p["seed"],"cuda")
    if runtime("cuda")!=p["training_runtime"]:
        raise ValueError("Changed evaluation runtime")
    score(p,args.sha256,args.output)


if __name__=="__main__":
    main()
