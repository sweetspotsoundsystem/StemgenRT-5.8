"""Test whether skipping leading digital silence improves a frozen separator.

Each training clip gets nine physical inputs. Across histories the same
final 55,296 stereo frames are retained byte for byte. The real-history
control must reproduce the earlier original estimate for all 1,260 inputs.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from . import leading_silence as lead
from . import leading_silence_metrics as metrics
from . import mirrored_phase_evaluation as pilot
from .peer_readout_training import allowed, read, save, sha, record_lock
from .rhythm_frozen import configure_gpu

RULE = metrics.RULE
native = pilot.native


def validate(p, path, digest):
    if (read(path)!=p or sha(path)!=digest or p["schema"]!=metrics.SCHEMA or p["objective"]!=RULE
            or p["score_device"]!="cuda" or p["fit_device"] is not None or p["analytic_fits"] or p["optimizer_updates"]
            or pilot.streams.BLOCK!=RULE["recorded_block"] or pilot.streams.cascade.BLOCK!=RULE["postprocess_block"]
            or (pilot.inputs.SIZE,pilot.inputs.START,pilot.inputs.STOP)!=(lead.WIDTH,120832,152576)
            or lead.INTERVALS["later"]!=(pilot.inputs.START-lead.ORIGIN,pilot.inputs.STOP-lead.ORIGIN)):
        raise ValueError("Changed silent-prefix protocol")
    allowed(p)
    metrics.phase.clip_schedule(p["clips"])
    before = pilot.bound(p["comparison_plan"])
    fields = ("clips","training_runtime","gpu_uuid","target_source","commercial_training","teacher_gain",
              "models","manifest","peers","shrinkage","vocal_stream_block_samples","refine_vocal_roundoff",
              "native_graph","history","original_plan")
    if (before["schema"]!=metrics.phase.SCHEMA or before["objective"]!=pilot.RULE
            or not set(before["stop_files"])<=set(p["stop_files"])
            or any(p[k]!=before[k] for k in fields) or not p["refine_vocal_roundoff"]
            or p["vocal_stream_block_samples"]!=32768 or not math.isfinite(p["teacher_gain"])
            or sha(p["native_graph"]["path"])!=p["native_graph"]["sha256"]):
        raise ValueError("The comparison requires the same separator and inputs")
    return before


def baseline(p, file, signature):
    reference = read(file)
    if (sha(file)!=signature or reference["plan_sha256"]!=p["comparison_plan"]["sha256"]
            or reference["optimizer_updates"] or reference["analytic_fits"]
            or reference["physical_inputs"]!=1260 or not reference["exact_residual"]
            or reference["matched_predictions"]!=840
            or set(reference["files"])!={f"{j:03d}.json" for j in range(140)}):
        raise ValueError("Missing paired original playback")
    return reference


def baseline_record(p, summary, file, index):
    path = file.parent/"excerpts"/f"{index:03d}.json"
    row = pilot.bound(dict(path=str(path),sha256=summary["files"][path.name]))
    if (row["index"]!=index or row["plan_sha256"]!=p["comparison_plan"]["sha256"] or row["device"]!="cuda:0"
            or row["optimizer_updates"] or set(row["views"])!=set(metrics.KINDS)):
        raise ValueError("Mismatched original control")
    return row["views"]


def energy(t):
    return t.double().square().sum((-1,-2)).cpu().tolist()


def matched_prior(row, prior, original_hash):
    later = row["intervals"]["later"]
    if (any(later[k]!=prior[k] for k in ("mix_energy","target_energy","frames"))
            or later["errors"]["recorded"]!=prior["errors"]["original"]
            or prior["exact_residual"] is not True or row["exact_residual"] is not True
            or original_hash!=prior["source_sha256"]["original"]):
        raise ArithmeticError("The recorded-history control changed")


def measure(trial, outputs, truth, prior):
    if (tuple(outputs)!=lead.SYSTEMS or tuple(trial)!=lead.SYSTEMS or truth.shape!=(4,2,lead.WIDTH)
            or truth.dtype!=torch.float32 or truth.device.type!="cpu"):
        raise ValueError("Incomplete experiment")
    common = trial["restart"]
    dry = torch.from_numpy(common)
    suffixes = {}
    prefix = {}
    for name, y in outputs.items():
        x = trial[name]
        if x[:,-lead.TAIL:].tobytes()!=common.tobytes():
            raise ArithmeticError("The common physical input changed")
        tail = lead.checked_tail(x,name,y)
        suffixes[name] = torch.from_numpy(tail)
        pre = x[:,:lead.LENGTHS[name]]
        prefix[name] = dict(input_sha256=native.digest(pre),energy=float(np.square(pre.astype("d")).sum()),
                            output_sha256=native.digest(y))
    if any(prefix[k]["energy"]!=0. for k in ("short","silence","restart")):
        raise ArithmeticError("Silence was not exact")
    first = lead.leading_frames(common)
    row = dict(common_sha256=native.digest(common), initial_zeros=first, prefix=prefix,
               silence_peak=float(np.abs(outputs["silence"][...,:lead.PREFIX]).max()),
               exact_residual=True, same_suffix=True, intervals={})
    for name,(a,b) in lead.INTERVALS.items():
        y = truth[...,lead.ORIGIN+a:lead.ORIGIN+b].to("cuda",torch.float64)
        mix = dry[...,a:b].to("cuda")
        errors = {k:energy(v[...,a:b].to("cuda",torch.float64)-y) for k,v in suffixes.items()}
        data = dict(frames=b-a, mix_energy=energy(mix), target_energy=energy(y), errors=errors)
        metrics.validate(data)
        row["intervals"][name] = data
    source = dict(zip(metrics.ROLES,torch.from_numpy(outputs["recorded"]),strict=True))
    original_hash = pilot.checkpoint.state_sha256(source)
    matched_prior(row,prior,original_hash)
    row["original_control_sha256"]=original_hash
    return row


def native_trial(path, digest, x, y):
    """Use the existing CUDA-hidden ONNX worker on one complete physical history."""
    command = [sys.executable,"-Bu","-m","stemgenrt.native_origin_replay",
               "--plan",str(path),"--sha256",digest,"--frames",str(x.shape[-1]),"--audio",native.digest(x)]
    with subprocess.Popen(command, env=dict(os.environ,CUDA_VISIBLE_DEVICES=""),
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        try:
            host = native.exchange(child,x)
        except BaseException:
            if child.poll() is None:
                child.kill()
            raise
    lead.checked_render(x,lambda _:host)
    return pilot.compare(host,y)


def summarize_native(paired, cases):
    expected = {(i,kind,name) for i in RULE["native_clips"] for kind in RULE["native_kinds"] for name in metrics.PLAYBACK}
    names = {f"{i:03d}/{k}/{name}" for i,k,name in expected}
    if set(paired)!=names:
        raise ValueError("Missing native control")
    samples = outside = 0
    peak = 0.
    for i,kind,name in sorted(expected):
        row = paired[f"{i:03d}/{kind}/{name}"]
        if (row["samples"]!=8*(lead.LENGTHS[name]+lead.TAIL)
                or type(row["outside"]) is not int or not 0<=row["outside"]<=row["samples"]
                or not math.isfinite(row["peak"]) or row["peak"]<0.
                or (row["outside"] and row["peak"]<=RULE["absolute"])
                or row["cuda_sha256"]!=cases[i][kind]["prefix"][name]["output_sha256"]
                or any(len(bytes.fromhex(row[k]))!=32 for k in ("cuda_sha256","native_sha256"))):
            raise ValueError("Changed numerical comparison")
        samples += row["samples"]
        outside += row["outside"]
        peak = max(peak,row["peak"])
    return dict(inputs=len(names),samples=samples,outside=outside,peak=peak)


@torch.inference_mode()
def run(path,digest,evidence,signature,out):
    p = read(path)
    validate(p,path,digest)
    prior = baseline(p,evidence,signature)
    configure_gpu(p)
    renderer = pilot.inputs.Renderer(p)
    actor = pilot.streams.Concurrent(renderer)
    (out/"excerpts").mkdir(parents=True, exist_ok=True)
    cases,files,paired,pending = [],{},{},{}
    def poll(wait=False):
        for name,job in list(pending.items()):
            if wait or job.done():
                allowed(p)
                paired[name] = job.result()
                del pending[name]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i,item in enumerate(p["clips"]):
            allowed(p)
            earlier = baseline_record(p,prior,evidence,i)
            file = out/"excerpts"/f"{i:03d}.json"
            with record_lock(file.with_suffix(".lock")):
                if file.exists():
                    raise FileExistsError("Refusing to overwrite a previous measurement")
                media = renderer.material(item)
                context = lead.prefixes(media["drums"].numpy(),media["vocals"].numpy(),i)
                results = {}
                for kind in metrics.KINDS:
                    allowed(p)
                    poll()
                    wave,truth = pilot.physical(media,kind)
                    trials = lead.trials(wave.numpy(),context)
                    outputs = lead.matched(trials,actor.render_many)
                    results[kind] = measure(trials,outputs,truth,earlier[kind])
                    if i in RULE["native_clips"] and kind in RULE["native_kinds"]:
                        for key in metrics.PLAYBACK:
                            pending[f"{i:03d}/{kind}/{key}"] = pool.submit(native_trial,path,digest,trials[key],outputs[key])
                    del outputs,trials
                value = dict(index=i, plan_sha256=digest,device="cuda:0",optimizer_updates=0,analytic_fits=0,
                             prior_sha256=prior["files"][file.name],views=results)
                save(file,value)
                cases.append(results)
                files[file.name] = sha(file)
            print(datetime.now(timezone.utc).isoformat(), i+1,"of", len(p["clips"]), flush=True)
        poll(True)
    allowed(p)
    playback = summarize_native(paired,cases)
    domains = metrics.summarize(p["clips"],cases)
    numerical = playback["outside"]<=RULE["maximum_outside"]
    passed = numerical and all(g["passed"] for g in domains.values())
    report = dict(plan_sha256=digest, comparison_sha256=signature, files=files, paired=paired, native=playback,
                  domains=domains, passed_pilot=passed, physical_inputs=len(cases)*len(metrics.KINDS),
                  matched_predictions=len(cases)*len(metrics.KINDS), exact_residual=True,
                  stream_counters=actor.counters(),optimizer_updates=0,analytic_fits=0,deployment_qualified=False)
    save(out/"result.json", report)
    print("Passed pilot",passed,flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("plan","evidence","output"):
        cli.add_argument("--"+arg,type=Path,required=True)
    for arg in ("sha256","evidence-sha256"):
        cli.add_argument("--"+arg,required=True)
    args = cli.parse_args()
    run(args.plan,args.sha256,args.evidence,args.evidence_sha256,args.output)


if __name__=="__main__":
    main()
