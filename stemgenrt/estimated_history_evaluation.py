"""Evaluate estimated and known Bass histories at fixed edit markers on CUDA."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import torch

from . import data, estimated_bass_history as signal, estimated_history_metrics as metrics
from . import recurrent_history as prior, recurrent_history_data as cfg, recurrent_history_evaluation as history
from .peer_readout_training import allowed, read, save, record_lock, sha
from .rhythm_frozen import configure_gpu, read_song

RULE = metrics.RULE


def validate(plan,path,digest):
    if (read(path)!=plan or sha(path)!=digest or plan["schema"]!=metrics.SCHEMA
            or plan["objective"]!=RULE or plan["score_device"]!="cuda" or plan["fit_device"] is not None
            or plan["optimizer_updates"] or plan["analytic_fits"] or plan["seed"]!=cfg.SEED
            or (cfg.COMMON,cfg.HOP,cfg.CUT,cfg.ORIGIN)!=(4096,128,90112,94336)
            or prior.CONDITIONS!={"stop":0.,"quiet":.25}):
        raise ValueError("Changed continuation protocol")
    allowed(plan)
    ref = plan["comparison_plan"]
    if sha(ref["path"])!=ref["sha256"]:
        raise ValueError("Changed history plan")
    parent = read(ref["path"])
    fields = ("models","artists","manifest","commercial_training","training_runtime","gpu_uuid","seed","peers")
    if (parent["schema"]!=cfg.SCHEMA or parent["optimizer_updates"] or parent["score_device"]!="cuda"
            or any(plan[k]!=parent[k] for k in fields)
            or not set(parent["stop_files"])<=set(plan["stop_files"])
            or len(plan["artists"])!=70 or len({r["item"]["artist"] for r in plan["artists"]})!=70
            or sum("bass" in r["selected"] for r in plan["artists"])!=RULE["artists"]
            or parent["objective"]["windows"]!=RULE["windows"]):
        raise ValueError("Mismatched frozen model or training artists")
    return parent


def historical(p):
    record = p["comparison_results"]
    root = Path(record["path"])
    result = read(root)
    if (sha(root)!=record["sha256"] or result["plan_sha256"]!=p["comparison_plan"]["sha256"]
            or result["optimizer_updates"] or set(result["files"])!={f"{i:03d}.json" for i in range(70)}):
        raise ValueError("Invalid paired history evidence")
    entries = {}
    for i,artist in enumerate(p["artists"]):
        path = root.parent/f"{i:03d}.json"
        old = read(path)
        if (sha(path)!=result["files"][path.name] or old["plan_sha256"]!=result["plan_sha256"]
                or old["device"]!="cuda:0" or old["item"]!=artist
                or ("bass" in artist["selected"])!=("bass" in old["results"])):
            raise ValueError("Prior excerpt changed")
        if "bass" in old["results"]:
            entries[i] = old["results"]["bass"]
            if set(entries[i])!=set(prior.CONDITIONS):
                raise ValueError("Missing paired continuation")
    return entries


def stimuli(media,kind):
    """Return candidate input first. The absent input is an evaluation control only."""
    if kind in prior.CONDITIONS:
        (absent,actual),target = prior.inputs(media,"bass",kind)
        return actual,absent,target
    if kind!="natural":
        raise ValueError("Unknown continuation")
    x = media["mixture"]
    absent = x-media["bass"]
    begin = cfg.CUT-cfg.CROSSFADE
    ramp = signal.rise(cfg.CROSSFADE,x.device)
    absent[:,begin:cfg.CUT] = (absent[:,begin:cfg.CUT]*(1.-ramp)+x[:,begin:cfg.CUT]*ramp).float()
    absent[:,cfg.CUT:] = x[:,cfg.CUT:]
    return x[None],absent[None],media["bass"]


def continuation(model,x,state):
    y = prior.advance(model,x[...,cfg.SWAP:],state)[0][0]
    return y[:,cfg.SKIP:cfg.SKIP+signal.KEEP]


def estimate(model,x):
    """Candidate inputs are the frozen specialist and physical mixture only."""
    if x.shape!=(1,2,cfg.LENGTH) or not x.is_cuda:
        raise ValueError("Expected one registered CUDA excerpt")
    prefix = x[...,:cfg.SWAP]
    prediction,actual = prior.advance(model,prefix)
    trials,event = signal.prefixes(prefix[0],prediction[0])
    ordinary = continuation(model,x,actual)
    replayed,hashes = {},{}
    for k,other in trials.items():
        if not torch.equal(other[:,cfg.CUT:],prefix[0,:,cfg.CUT:]):
            raise ValueError("Changed observed continuation")
        hashes[k] = prior.hash_audio(other)
        state = prior.advance(model,other[None])[1]
        if not torch.equal(state.audio_history,actual.audio_history):
            raise ArithmeticError("The explicit audio buffer changed")
        replayed[k] = continuation(model,x,state)
        if k=="estimated":
            only = prior.transplant(actual,state,local=False,global_state=True)
            replayed["global_only"] = continuation(model,x,only)
    return ordinary,replayed,event,hashes


@torch.inference_mode()
def marked_estimate(model,x):
    """Return the candidate for the fixed scored interval using no reference."""
    original,replays,event,_ = estimate(model,x)
    return signal.blend(original,replays["estimated"],event["gate"])


def match(record,previous):
    keys = ("energy","source_energy","future_sha256","absent_sha256","present_sha256")
    if (any(record[k]!=previous[k] for k in keys)
            or record["errors"]["ordinary"]!=previous["errors"]["11"]
            or record["errors"]["oracle"]!=previous["errors"]["00"]
            or record["oracle_difference"]!=previous["change_from_absent"]["11"]
            or not all(previous[k] for k in ("same_audio_history","exact_replay","exact_transplant"))):
        raise ArithmeticError("The paired control changed")


@torch.inference_mode()
def measure(peers,media,kind,previous):
    x,absent,target = stimuli(media,kind)
    if not torch.equal(x[...,cfg.CUT:],absent[...,cfg.CUT:]):
        raise ArithmeticError("The common suffix changed")
    model = peers["bass"]
    ordinary,replayed,event,hashes = estimate(model,x)
    candidate = signal.blend(ordinary,replayed["estimated"],event["gate"])
    state = prior.advance(model,absent[...,:cfg.SWAP])[1]
    replayed["oracle"] = continuation(model,absent,state)
    results,unmatched = signal.combine(ordinary,replayed,event["gate"])
    if not torch.equal(candidate,results["estimated"]):
        raise ArithmeticError("Control data changed the candidate")
    fixed = {}
    for name in ("drums","vocals"):
        net = peers[name]
        fixed[name] = continuation(net,x,prior.advance(net,x[...,:cfg.SWAP])[1])
    dr,vo = fixed["drums"],fixed["vocals"]
    span = slice(cfg.ORIGIN,cfg.ORIGIN+signal.KEEP)
    dry = x[0,:,span]
    correct = target[:,span]
    other = media["other"][:,span]
    record = dict(energy=prior.levels(dry),source_energy=prior.levels(correct),
                  future_sha256=prior.hash_audio(x[...,cfg.CUT:]),
                  absent_sha256=prior.hash_audio(absent[...,:cfg.CUT]),
                  present_sha256=prior.hash_audio(x[...,:cfg.CUT]),
                  prefix_sha256=hashes,event=event,unmatched=unmatched,errors={},output_sha256={},
                  same_continuation=True,exact_residual=True,unchanged_drums_vocals=True,
                  fixed_sha256={k:prior.hash_audio(y) for k,y in fixed.items()},
                  oracle_difference=prior.levels(ordinary.double()-results["oracle"].double()))
    for name,bass in results.items():
        residual = dry-((dr+bass)+vo)
        record["errors"][name] = dict(bass=prior.levels(bass.double()-correct.double()),
                                     other=prior.levels(residual.double()-other.double()))
        record["output_sha256"][name] = dict(bass=prior.hash_audio(bass),other=prior.hash_audio(residual))
    metrics.check(kind,record)
    if kind in prior.CONDITIONS:
        match(record,previous)
    return record


def run(path,digest,out):
    p = read(path)
    validate(p,path,digest)
    controls = historical(p)
    configure_gpu(p)
    peers = history.load_models(p)
    m = p["manifest"]
    tracks = {t.track_id:t for t in data.load_manifest(
        m["path"],expected_split="train",expected_sha256=m["sha256"],verify_audio_hashes=False).tracks}
    (out/"excerpts").mkdir(parents=True,exist_ok=True)
    files = {}
    groups = defaultdict(list)
    for i,earlier in controls.items():
        allowed(p)
        key = p["artists"][i]
        marker = key["selected"]["bass"]
        item = key["item"] | {"offsets":[marker["offset"]]}
        file = out/"excerpts"/f"{i:03d}.json"
        with record_lock(file.with_suffix(".lock")):
            if file.exists():
                raise FileExistsError("Previous measurement exists")
            material, = read_song(p,tracks,item,cfg.LENGTH)
            if cfg.active(material,"bass")!=marker["reference_power"]:
                raise ArithmeticError("The recording level or selection changed")
            media = {k:v.to("cuda") for k,v in material.items()}
            observations = {}
            for kind in signal.CONDITIONS:
                allowed(p)
                observations[kind] = measure(peers,media,kind,earlier.get(kind))
            group = "commercial" if item["root"]=="commercial_training" else "studio"
            groups[group].append(observations)
            save(file,dict(plan_sha256=digest,device="cuda:0",index=i,group=group,
                           paired=observations,optimizer_updates=0,analytic_fits=0))
            files[file.name] = sha(file)
        print(datetime.now(timezone.utc).isoformat(),len(files),"of",len(controls),flush=True)
    allowed(p)
    panels = metrics.summarize(groups)
    outcome = all(v["passed"] for v in panels.values())
    report = dict(plan_sha256=digest,files=files,groups=panels,passed_pilot=outcome,
                  excerpts=len(files),physical_inputs=3*len(files),prior_controls=2*len(files),
                  optimizer_updates=0,analytic_fits=0,deployment_qualified=False)
    save(out/"result.json",report)
    print("Passed marker screen",outcome,flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plan",type=Path,required=True)
    cli.add_argument("--sha256",required=True)
    cli.add_argument("--output",type=Path,required=True)
    args = cli.parse_args()
    run(args.plan,args.sha256,args.output)


if __name__=="__main__":
    main()
