"""Confirm a registered offline ensemble on commercial, studio and external complete songs."""
import argparse
from collections import Counter
import hashlib
import os
from pathlib import Path

import numpy as np
import torch

from . import fader_null, instrument_vocal_training, parallel_residual_vocals
from . import rate_shift_ensemble, shrinkage_catalogues, solo_routing_catalogues
from . import stereo_wiener_training as scoring, vocal_consensus_oracle
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, save, sha
from .vocal_symmetry_training import systems


SCHEMA = "offline-ensemble-full-songs-v1"
PANELS = ("studio", "commercial", "external")
ROLES = fader_null.SOURCES


def measure(inputs, targets, start, device, render, mode):
    """Score physical frames on CUDA while bounding extra metric memory for full songs."""
    if torch.device(device).type != "cuda":
        raise ValueError("Complete-song assessment requires the registered GPU")
    rows = []
    for index,wave in enumerate(inputs):
        if not 0 <= start < wave.shape[-1]:
            raise ValueError("No registered samples to score")
        separated = rate_shift_ensemble.offline_views(wave.numpy(), render, (mode,))
        mass = torch.zeros((),device=device,dtype=torch.float64)
        signal = torch.zeros(4,device=device,dtype=torch.float64)
        errors = {k:torch.zeros_like(signal) for k in separated}
        for at in range(start,wave.shape[-1],32768):
            sl = slice(at,at+32768)
            mix = wave[...,sl].to(device,torch.float64)
            refs = torch.stack([targets[k][index,...,sl] for k in ROLES]).to(device,torch.float64)
            mass += mix.square().sum()
            signal += refs.square().sum((-1,-2))
            for name, estimates in separated.items():
                actual = torch.from_numpy(estimates[...,sl]).to(device,torch.float64)
                errors[name] += (refs-actual).square().sum((-1,-2))
        hashes = {k:[hashlib.sha256(np.ascontiguousarray(v)).hexdigest() for v in y] for k,y in separated.items()}
        rows.append(dict(frames=wave.shape[-1]-start, mix_energy=mass.item(), signal=signal.tolist(),
                         errors={k:v.tolist() for k,v in errors.items()}, waveform_sha256=hashes, exact_residual=True))
    return rows


def qualifications(label, metrics):
    def floor(key, threshold):
        value = metrics[key]["mean"]
        return value is not None and value >= threshold
    external = label == "external"
    four = metrics["four_stems"]
    return dict(coverage=sum(four["artists"].values()) >= 20,
                four_stems=floor("four_stems",.020 if external else .050) and four["ci95"][0] > 0,
                vocals=floor("vocals",-.010 if external else .020),
                other=floor("other",-.010 if external else 0.),
                drums=floor("drums",-.020),bass=floor("bass",-.020),
                interventions=all(metrics[k]["mean"] is None or floor(k,-.050) for k in scoring.KINDS[1:]))


def report(plan, digest, out):
    arm = plan["selected"]
    panels, coverage, files, criteria = {}, {}, {}, {}
    rule = plan["objective"]
    for label in PANELS:
        spec = plan["assessments"][label];docs=[];frames=0
        for i,item in enumerate(spec["songs"]):
            key=f"{label}/{i:03}.json";f=out/key;row=read(f)
            if row["item"] != item or row["plan_sha256"] != digest or row["device"] != "cuda:0":
                raise ValueError("Changed registered recording")
            if [v["offset"] for v in row["guards"]] != item["offsets"] or not row["song"]["exact_residual"]:
                raise ValueError("Incomplete physical interventions")
            for guard in row["guards"]:
                if not all(guard[k]["exact_residual"] for k in scoring.KINDS[1:]):
                    raise ValueError("Lost exact residual on a source intervention")
            docs.append(row);files[key]=sha(f);frames+=row["song"]["frames"]
        groups=Counter(x["item"]["root"] for x in docs)
        if len(docs)!=rule["counts"][label] or len({v["item"]["artist"] for v in docs})!=len(docs):
            raise ValueError("Incomplete artist coverage")
        results=[(x["item"]["root"],scoring.artist(x,arm,"original")) for x in docs]
        panels[label]={k:solo_routing_catalogues.interval({g:[x[k] for group,x in results if group==g and x[k] is not None]
                        for g in sorted(groups)},plan["seed"],spec["equal_corpus_weight"]) for k in results[0][1]}
        criteria[label]=qualifications(label,panels[label])
        coverage[label]=dict(artists=len(docs),groups=dict(groups),frames=frames,physical_views=13*len(docs))
    save(out/"result.json",dict(plan_sha256=digest,endpoint_sha256=sha(out/"endpoint.json"),selected=arm,files=files,
         panels=panels,coverage=coverage,criteria=criteria,qualifies=all(all(v.values()) for v in criteria.values()),optimizer_updates=0))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("score","report"));cli.add_argument("--plan",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True);cli.add_argument("--sha256",required=True);cli.add_argument("--panel",choices=PANELS)
    args=cli.parse_args();plan=read(args.plan);digest=sha(args.plan)
    if (digest!=args.sha256 or plan["schema"]!=SCHEMA or bool(args.panel)!=(args.stage=="score") or plan["optimizer_updates"]!=0
            or plan["selected"] not in ("rate","offset") or not plan["refine_vocal_roundoff"] or plan["vocal_stream_block_samples"]!=32768
            or any(sha(k)!=v for k,v in (plan["source_bindings"]|plan["input_bindings"]).items())):
        raise ValueError("Changed complete-song experiment")
    allowed(plan);out=args.output;out.mkdir(exist_ok=True)
    ep=dict(plan_sha256=digest,pilot_result_sha256=plan["pilot"]["result_sha256"],selected=plan["selected"],optimizer_updates=0)
    if (out/"endpoint.json").exists():
        if read(out/"endpoint.json")!=ep:raise ValueError("Changed offline renderer or pilot")
    elif args.stage=="score":save(out/"endpoint.json",ep)
    if args.stage=="report":
        report(plan,digest,out);return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=plan["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("Registered GPU unavailable")
    configure(plan["seed"],"cuda")
    if runtime("cuda")!=plan["training_runtime"]:raise ValueError("Changed registered CUDA runtime")
    device=torch.device("cuda:0");children=systems(plan,device);peers=fader_null.peer_models(children)
    donors,knots=vocal_consensus_oracle.sources(plan,peers,device);schedule,model=donors["joint"]
    def render(wave):
        return parallel_residual_vocals.render(peers,torch.from_numpy(wave)[None],device,plan["teacher_gain"],model,knots,
                                               schedule,refine_roundoff=True,block=32768)[0].numpy()
    def evaluate(inputs,refs,start):
        return measure(inputs,refs,start,device,render,plan["selected"])
    if args.panel=="studio":
        instrument_vocal_training.score_panel(plan,digest,out,children,"studio",device,evaluate,interventions=scoring.views,kinds=scoring.KINDS)
    else:
        shrinkage_catalogues.score_panel(plan,digest,out,args.panel,device,evaluate)


if __name__=="__main__":
    main()
