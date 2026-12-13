"""Run the signed percussion pilot on nine physical inputs per training excerpt."""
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

from . import balanced_backing as cue
from . import balanced_backing_metrics as metrics
from . import leading_silence_evaluation as earlier
from . import mirrored_phase_evaluation as pilot
from .peer_readout_training import allowed, read, save, sha, record_lock
from .rhythm_frozen import configure_gpu

RULE = metrics.RULE
native = pilot.native


def validate(p,path,digest):
    if (read(path)!=p or sha(path)!=digest or p["schema"]!=metrics.SCHEMA or p["objective"]!=RULE
            or p["score_device"]!="cuda" or p["fit_device"] is not None or p["analytic_fits"] or p["optimizer_updates"]
            or pilot.streams.BLOCK!=RULE["recorded_block"] or pilot.streams.cascade.BLOCK!=RULE["postprocess_block"]
            or (pilot.inputs.SIZE,pilot.inputs.START,pilot.inputs.STOP)!=(cue.WIDTH,RULE["start"],RULE["stop"])
            or any(pilot.RULE[k]!=RULE[k] for k in ("absolute","relative"))):
        raise ValueError("Changed signed percussion protocol")
    allowed(p)
    metrics.previous.phase.clip_schedule(p["clips"])
    before = pilot.bound(p["comparison_plan"])
    fields = ("clips","training_runtime","gpu_uuid","target_source","commercial_training","teacher_gain",
              "models","manifest","peers","shrinkage","vocal_stream_block_samples","refine_vocal_roundoff",
              "native_graph","history","original_plan")
    if (before["schema"]!=pilot.metrics.SCHEMA or before["objective"]!=pilot.RULE
            or not set(before["stop_files"])<=set(p["stop_files"])
            or any(p[k]!=before[k] for k in fields) or not p["refine_vocal_roundoff"]
            or p["vocal_stream_block_samples"]!=32768 or not math.isfinite(p["teacher_gain"])
            or sha(p["native_graph"]["path"])!=p["native_graph"]["sha256"]):
        raise ValueError("The comparison requires the same separator and inputs")
    return before


def signatures(signals):
    return {k:native.digest(v) for k,v in signals.items()}


def checked_baseline(row,prior):
    if (any(row[k]!=prior[k] for k in ("mix_energy","target_energy","frames","exact_residual"))
            or row["errors"]["original"]!=prior["errors"]["original"]
            or row["original_control_sha256"]!=prior["source_sha256"]["original"]
            or row["exact_residual"] is not True):
        raise ArithmeticError("The original separator control changed")


def measure(kind,wave,truth,trials,mixed,outputs,odd,gain,prior):
    if (tuple(outputs)!=cue.SYSTEMS or tuple(odd)!=cue.KINDS or truth.shape!=(4,2,cue.WIDTH)
            or truth.dtype!=torch.float32 or truth.device.type!="cpu"):
        raise ValueError("Incomplete comparisons")
    common = wave.numpy()
    if common.tobytes()!=trials["original"].tobytes():
        raise ArithmeticError("Changed physical input")
    y = outputs["original"]
    source = dict(zip(metrics.ROLES,torch.from_numpy(y),strict=True))
    interval = slice(RULE["start"],RULE["stop"])
    target = truth[...,interval].to("cuda",torch.float64)
    row = dict(mix_energy=earlier.energy(wave[...,interval].to("cuda")),target_energy=earlier.energy(target),
               frames=target.shape[-1],gain=gain,errors={},hints={},exact_residual=True,unchanged_drums_vocals=True,
               original_control_sha256=pilot.checkpoint.state_sha256(source),
               input_sha256=signatures(trials),render_sha256=signatures(mixed),output_sha256=signatures(outputs))
    for key,z in outputs.items():
        cue.checked_render(common,lambda _,v=z:v)
        if any(z[j].tobytes()!=y[j].tobytes() for j in (0,2)):
            raise ArithmeticError("A protected output changed")
        device = torch.from_numpy(z[...,interval]).to("cuda",torch.float64)
        row["errors"][key] = earlier.energy(device-target)
        if key=="original":
            energy = earlier.energy(device)
            row["hints"]["activity"] = energy[0]+energy[2]
    for key,v in odd.items():
        row["hints"]["odd_"+key] = earlier.energy(torch.from_numpy(v[...,interval]).to("cuda",torch.float64))
    metrics.validate(kind,row)
    checked_baseline(row,prior)
    return row


def native_render(path,digest,wave):
    command = [sys.executable,"-Bu","-m","stemgenrt.native_origin_replay",
               "--plan",str(path),"--sha256",digest,"--frames",str(cue.WIDTH),"--audio",native.digest(wave)]
    with subprocess.Popen(command,env=dict(os.environ,CUDA_VISIBLE_DEVICES=""),
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE) as child:
        try:
            y = native.exchange(child,wave)
        except BaseException:
            if child.poll() is None:
                child.kill()
            raise
    return cue.checked_render(wave,lambda _:y)


def paired_native(path,digest,back,alone,views):
    """Recompute all operations on the candidate path, including the bias."""
    if set(views)!=set(RULE["native_kinds"]):
        raise ValueError("Missing native input")
    controls = {k:native_render(path,digest,back[k]) for k in metrics.CACHED}
    data = {"alone/"+k:pilot.compare(v,alone[k]) for k,v in controls.items()}
    for kind,(trials,actual) in views.items():
        outputs = {k:native_render(path,digest,trials[k]) for k in metrics.PLAYBACK[:-1]}
        outputs["half"] = cue.half_step(trials["original"],outputs,controls)
        for k,z in outputs.items():
            data[kind+"/"+k] = pilot.compare(z,actual[k])
    return data


def summarize_native(paired,hashes):
    if set(paired)!=set(hashes):
        raise ValueError("Incomplete native comparison")
    expected = set()
    for i in RULE["native_clips"]:
        expected.update(f"{i:03d}/alone/{k}" for k in metrics.CACHED)
        expected.update(f"{i:03d}/{kind}/{k}" for kind in RULE["native_kinds"] for k in metrics.PLAYBACK)
    if set(paired)!=expected:
        raise ValueError("Missing pairs")
    samples = outside = 0
    peak = 0.
    for name in sorted(paired):
        item = paired[name]
        if (item["samples"]!=8*cue.WIDTH or type(item["outside"]) is not int
                or not 0<=item["outside"]<=item["samples"] or not math.isfinite(item["peak"]) or item["peak"]<0.
                or (item["outside"] and item["peak"]<=RULE["absolute"]) or item["cuda_sha256"]!=hashes[name]
                or any(len(bytes.fromhex(item[k]))!=32 for k in ("cuda_sha256","native_sha256"))):
            raise ValueError("Changed numerical comparison")
        samples += item["samples"]
        outside += item["outside"]
        peak = max(peak,item["peak"])
    return dict(inputs=len(paired),samples=samples,outside=outside,peak=peak)


@torch.inference_mode()
def run(path,digest,evidence,signature,out):
    p = read(path)
    validate(p,path,digest)
    prior = earlier.baseline(p,evidence,signature)
    configure_gpu(p)
    renderer = pilot.inputs.Renderer(p)
    actor = pilot.streams.Concurrent(renderer)
    (out/"excerpts").mkdir(parents=True,exist_ok=True)
    cases,files,paired,pending,hashes = [],{},{},{},{}
    def poll(wait=False):
        for i,work in list(pending.items()):
            if wait or work.done():
                allowed(p)
                paired.update({f"{i:03d}/"+k:v for k,v in work.result().items()})
                del pending[i]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i,item in enumerate(p["clips"]):
            allowed(p)
            poll()
            old = earlier.baseline_record(p,prior,evidence,i)
            file = out/"excerpts"/f"{i:03d}.json"
            with record_lock(file.with_suffix(".lock")):
                if file.exists():
                    raise FileExistsError("Refusing to overwrite measurements")
                media = renderer.material(item)
                back = cue.backgrounds(media["drums"].numpy(),media["vocals"].numpy())
                alone = cue.render_set(back,actor.render_many)
                results,views = {},{}
                for kind in metrics.KINDS:
                    allowed(p)
                    wave,truth = pilot.physical(media,kind)
                    trials,gain = cue.mixtures(wave.numpy(),back)
                    mixed = cue.render_set(trials,actor.render_many)
                    outputs,odd = cue.comparisons(trials,mixed,alone,gain)
                    row = measure(kind,wave,truth,trials,mixed,outputs,odd,gain,old[kind])
                    results[kind] = row
                    if i in RULE["native_clips"] and kind in RULE["native_kinds"]:
                        keys = metrics.PLAYBACK[:-1]
                        views[kind] = ({k:trials[k] for k in keys},
                                       dict(half=outputs["half"],**{k:mixed[k] for k in keys}))
                        for k in metrics.PLAYBACK:
                            key = "output_sha256" if k=="half" else "render_sha256"
                            hashes[f"{i:03d}/{kind}/{k}"] = row[key][k]
                    del outputs,mixed,trials,odd
                cached = dict(input_sha256=signatures(back),render_sha256=signatures(alone))
                if views:
                    for k in metrics.CACHED:
                        hashes[f"{i:03d}/alone/{k}"] = cached["render_sha256"][k]
                    pending[i] = pool.submit(paired_native,path,digest,back,alone,views)
                value = dict(index=i,plan_sha256=digest,device="cuda:0",optimizer_updates=0,analytic_fits=0,
                             prior_sha256=prior["files"][file.name],background=cached,views=results)
                save(file,value)
                cases.append(results)
                files[file.name] = sha(file)
            print(datetime.now(timezone.utc).isoformat(),i+1,"of",len(p["clips"]),flush=True)
        poll(True)
    allowed(p)
    playback = summarize_native(paired,hashes)
    domains = metrics.summarize(p["clips"],cases)
    passed = playback["outside"]<=RULE["maximum_outside"] and all(g["passed"] for g in domains.values())
    count = len(cases)*len(metrics.KINDS)
    report = dict(plan_sha256=digest,comparison_sha256=signature,files=files,paired=paired,native=playback,
                  domains=domains,passed_pilot=passed,physical_inputs=count,matched_predictions=count,
                  exact_residual=True,unchanged_drums_vocals=True,optimizer_updates=0,analytic_fits=0,
                  renders=count*len(cue.MIXED)+len(cases)*len(cue.ALONE),
                  stream_counters=actor.counters(),deployment_qualified=False)
    save(out/"result.json",report)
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
