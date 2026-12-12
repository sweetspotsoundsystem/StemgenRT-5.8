"""Test fallback rounding on preselected intervals, then on complete physical recordings.

The local interval stage is required before the full comparison. Neither
stage trains, changes the upstream separator or writes a deployable model.
"""
import argparse
from datetime import datetime,timezone
import math
import os
from pathlib import Path
import sys

import torch
import numpy as np

from . import paired_playback_diagnostic as trace
from . import rounding_comparison as audit
from .peer_readout_training import allowed,read,sha,save,record_lock
from .rhythm_frozen import configure_gpu

source,native,full = trace.source,trace.native,trace.full
SCHEMA = "residual-rounding-in-playback-v1"
CASES = (("studio","vocals_solo"), ("studio","natural"), ("commercial","vocals_solo"), ("commercial","drums_solo"))
OUTSIDE = (6222,0,18693,0)
REPLAY = ("released","raw","inward")
RULE = dict(cases=list(map(list,CASES)), prior_outside=list(OUTSIDE), reference=list(REPLAY), primary="repaired",
            physical_frames=[8114400,8114400,9254650,9254650], required_stem_bounds=8, width=1024,
            local_case=["studio","vocals_solo"], local_must_be_clean=True, numerical_exceptions=0,
            accepted_unchanged=True, preserve_original=True, unchanged_estimates_are_control=True,
            atol=2.e-5, rtol=2.e-4, new_fits=0, full_quality_decision=False)


def require(plan, path, digest):
    allowed(plan)
    if (sha(path)!=digest or read(path)!=plan or plan["schema"]!=SCHEMA or plan["objective"]!=RULE
            or plan["optimizer_updates"] or plan["analytic_fits"] or plan["fit_device"] is not None
            or plan["score_device"]!="cuda" or len(plan["observations"])!=len(CASES)):
        raise ValueError("Rounding study changed")
    previous = source._bound(plan["prior_catalogue"])
    localization = source._bound(plan["diagnostic"])
    shared = ("assessments","target_source","reverse_endpoint","native_graph","gpu_uuid","training_runtime",
              "manifest","peers","models","teacher_gain","whole_song_schedule","seed")
    if (any(plan[k]!=previous[k] or plan[k]!=localization[k] for k in shared)
            or localization["schema"]!=source.SCHEMA or localization["prior_catalogue"]!=plan["prior_catalogue"]
            or previous["objective"]["tolerance"]!=[RULE["atol"],RULE["rtol"]]
            or not set(localization["stop_files"])<=set(plan["stop_files"])):
        raise ValueError("Different separator, recording or tolerance")
    records=[]
    for i,(label,kind) in enumerate(CASES):
        item=plan["observations"][i]
        row=source._bound(item["native"])
        scored=source._bound(item["cuda"])
        prior=scored["views"][kind]
        if (row["panel"]!=label or row["kind"]!=kind or row["index"]!=0 or row["frames"]!=RULE["physical_frames"][i]
                or row["scored_sha256"]!=item["cuda"]["sha256"] or row["plan_sha256"]!=plan["prior_catalogue"]["sha256"]
                or row["source_sha256"]!=scored["plan_sha256"] or row["source_sha256"]!=plan["whole_song_schedule"]["sha256"]
                or not row["exact_residual"] or not row["repeat_matched"] or not prior["exact_residual"]
                or prior["frames"]!=row["frames"] or row["native_device"]!="cpu" or row["device"]!="cuda:0"
                or row["optimizer_updates"] or scored["device"]!="cuda:0"
                or [row["comparison"][k]["outside"] for k in REPLAY]!=[0,0,OUTSIDE[i]]):
            raise ValueError("Wrong historical comparison")
        records.append((row,prior))
    if (plan["observations"][0]!=localization["observations"][0] or plan["observations"][1]!=localization["observations"][3]
            or any(x["native"] in [y["native"] for y in localization["observations"]] for x in plan["observations"][2:])
            or plan["transport_bytes"]!=sum(96*row["frames"] for row,_ in records)):
        raise ValueError("Incorrect input schedule")
    return records


def descriptor(values, frames):
    if tuple(values)!=REPLAY:
        raise ValueError("Wrong control order")
    if any(x.dtype!=np.float32 or x.shape!=(4,2,frames) or not np.isfinite(x).all() for x in values.values()):
        raise ValueError("Malformed control bank")
    return dict(frames=frames,bytes=96*frames,hashes={k:native.stereo(x) for k,x in values.items()})


def native_controls(plan, path, digest, index):
    """Produce and authenticate only the previously frozen ONNX controls."""
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="" or torch.cuda.is_available():
        raise RuntimeError("Native control preparation requires hidden CUDA")
    if type(index) is not int or not 0<=index<len(CASES):
        raise ValueError("Unknown numerical input")
    row,_=require(plan,path,digest)[index]
    dry=source.get_audio(plan,*CASES[index])
    if native.digest(dry)!=row["input_sha256"]:
        raise ValueError("Physical recording changed")
    observed,certificates=native.render(dry,path,digest)
    allowed(plan)
    source.verify_native(observed,row)
    if certificates!=row["bounds"]:
        raise ArithmeticError("Changed original native bounds")
    values={k:observed[k] for k in REPLAY}
    return values,descriptor(values,row["frames"])


def receive(pipe, receipt):
    n=receipt["frames"]
    if type(n) is not int or n<=0 or receipt["bytes"]!=96*n:
        raise ValueError("Invalid transfer length")
    values={}
    for k in REPLAY:
        buf=np.empty((4,2,n),dtype=np.float32)
        view=memoryview(buf).cast("B")
        while view:
            size=pipe.readinto(view)
            if not size:
                raise EOFError("Incomplete control bank")
            view=view[size:]
        values[k]=buf
    if descriptor(values,n)!=receipt:
        raise ArithmeticError("Signal changed in transport")
    return values


def transfer(pipe, bank):
    if tuple(bank)!=REPLAY:
        raise ValueError("Unexpected reference keys")
    for k in REPLAY:
        native.write_audio(pipe,bank[k])


def interval_results(plan,digest,materials,output):
    """Use local archived input pairs only. A failed control stops this stage."""
    diagnostic = source._bound(plan["diagnostic"])
    doc=read(materials/"result.json")
    if (doc["plan_sha256"]!=plan["diagnostic"]["sha256"] or len(doc["files"])!=len(source.CASES)
            or doc["optimizer_updates"] or doc["analytic_fits"]):
        raise ValueError("Missing paired observations")
    verify=read(materials.parent/"checks/independent-result.json")
    if verify["result_sha256"]!=sha(materials/"result.json") or verify["plan_sha256"]!=doc["plan_sha256"]:
        raise ValueError("Missing independent diagnostic verification")
    rows=[]
    for i,(label,kind) in enumerate(source.CASES):
        allowed(plan)
        f=materials/f"case-{i}.json"
        row=read(f)
        if (sha(f)!=doc["files"][f.name] or row["source"]!=diagnostic["observations"][i]
                or (row["panel"],row["kind"])!=(label,kind) or row["index"]!=i):
            raise ValueError("Mismatched interval identity")
        if row["fixture"] is None:
            if i!=3 or row["regions"]["selected"]:
                raise ValueError("Missing affected intervals")
            continue
        path=f.with_suffix(".npz")
        fixture=row["fixture"]
        if sha(path)!=fixture["sha256"] or fixture["starts"]!=row["regions"]["selected"]:
            raise ValueError("Changed interval contents")
        with np.load(path,allow_pickle=False) as archive:
            dry,host,gpu=audit.flatten(archive,fixture["starts"])
        result,outputs=audit.pair(dry,host,gpu)
        saved=output/f"intervals-{i}.npz"
        if saved.exists():
            raise FileExistsError("Previous arithmetic observations exist")
        save(saved,outputs,binary=True)
        rows.append(result|dict(index=i,group=label,kind=kind,inputs=fixture,output_sha256=sha(saved)))
    if len(rows)!=3 or rows[0]["index"]!=0:
        raise ValueError("Wrong number of interval replays")
    primary=rows[0]["comparison"]
    if primary["released"]["outside"] or primary["raw"]["outside"] or not primary["inward"]["outside"]:
        raise ArithmeticError("Original conditional failure absent")
    return dict(plan_sha256=digest,diagnostic_sha256=sha(materials/"result.json"),intervals=rows,
                primary_clean=primary["repaired"]["outside"]==0,optimizer_updates=0,analytic_fits=0,
                deployment_qualified=False)


def errors(values, truth):
    """Accumulate paired source losses without materializing full float64 recordings."""
    out=np.zeros(4,dtype=np.float64)
    for start in range(0,values.shape[-1],32768):
        sl=slice(start,start+32768)
        for j,reference in enumerate(truth):
            diff=values[j,:,sl].astype(np.float64)
            if reference is not None:
                diff-=reference[:,sl].numpy()
            out[j]+=np.square(diff).sum()
    if not np.isfinite(out).all():
        raise ArithmeticError("Nonfinite source energy")
    return out.tolist()


def condition(row,expected):
    stats=row["comparison"]
    if (any(stats[k]["outside"] for k in REPLAY[:-1]) or stats["inward"]["outside"]!=expected
            or not all(row[k]["previous_exact"] and row[k]["accepted_preserved"] and row[k]["exact_residual"]
                       for k in ("native","cuda"))):
        raise ArithmeticError("Changed numerical control")
    return stats["repaired"]["outside"]==0


@torch.inference_mode()
def complete(plan,digest,refs,ready,proof,output):
    if (not proof["permit_complete"] or proof["plan_sha256"]!=digest
            or proof["interval_sha256"]!=sha(output/"intervals.json")):
        raise ValueError("Missing interval approval")
    if (ready["plan_sha256"]!=digest or ready["bytes"]!=plan["transport_bytes"]
            or len(ready["payloads"])!=len(CASES) or ready["optimizer_updates"]):
        raise ValueError("Wrong native receipt")
    actor=trace.ObservedOrigins(full.direction.Renderer(plan))
    weights=full.load_weights(plan)
    files={};results=[]
    for i,(label,kind) in enumerate(CASES):
        allowed(plan)
        reference,expected=refs[i]
        entry=ready["payloads"][i]
        if (entry["frames"]!=reference["frames"]
                or any(entry["hashes"][k]!=reference["native_sha256"][k] for k in REPLAY)):
            raise ArithmeticError("Wrong reference order")
        path=output/f"recording-{i}.json"
        with record_lock(path.with_suffix(".lock")):
            if path.exists():
                raise FileExistsError("A previous recording result exists")
            host=receive(sys.stdin.buffer,entry)
            media=full.material(plan,label,plan["assessments"][label]["songs"][0],actor.source)
            wave,truth=full.physical(media,kind)
            dry=np.ascontiguousarray(wave.numpy())
            del media,wave
            if native.digest(dry)!=reference["input_sha256"]:
                raise ArithmeticError("Wrong complete waveform")
            observed=trace.gpu_values(actor,dry,weights,expected)
            gpu={k:observed[k] for k in REPLAY}
            del observed
            allowed(plan)
            result,outputs=audit.pair(dry,host,gpu)
            for k in REPLAY:
                if result["comparison"][k]!=reference["comparison"][k]:
                    raise ArithmeticError(f"Changed {k} comparison")
            ok=condition(result,OUTSIDE[i])
            loss={}
            for backend,bank in (("native",host),("cuda",gpu)):
                loss[backend]={k:errors(bank[k],truth) for k in ("released","inward")}
                loss[backend]["repaired"]=errors(outputs[backend],truth)
            for k in ("released","inward"):
                if not np.allclose(loss["cuda"][k],expected["errors"][k],rtol=1.e-10,atol=1.e-12):
                    raise ArithmeticError("Original paired errors changed")
            row=dict(plan_sha256=digest,index=i,group=label,kind=kind,frames=entry["frames"],
                     earlier=plan["observations"][i],input_sha256=reference["input_sha256"],errors=loss,
                     numerical_pass=ok,device="cuda:0",optimizer_updates=0,**result)
            allowed(plan)
            save(path,row)
            files[path.name]=sha(path)
            results.append(row)
            print(datetime.now(timezone.utc).isoformat(),label,kind,row["comparison"]["repaired"],flush=True)
            del dry,truth,host,gpu,outputs
    if sys.stdin.buffer.read(1):
        raise ValueError("Trailing native controls")
    allowed(plan)
    return dict(plan_sha256=digest,files=files,physical_inputs=len(results),counters=actor.counters(),
                numerical_pass=all(row["numerical_pass"] for row in results),
                before=sum(row["comparison"]["inward"]["outside"] for row in results),
                after=sum(row["comparison"]["repaired"]["outside"] for row in results),
                values=sum(row["comparison"]["repaired"]["samples"] for row in results),
                optimizer_updates=0,analytic_fits=0,deployment_qualified=False)


def entry(args):
    plan=read(args.plan)
    refs=require(plan,args.plan,args.sha256)
    output=args.output
    stage=args.stage
    target=output/("intervals.json" if stage=="intervals" else "result.json")
    with record_lock(target.with_suffix(".lock")):
        if target.exists():
            raise FileExistsError("Rounding result exists")
        configure_gpu(plan)
        if stage=="intervals":
            path=Path(plan["diagnostic"]["path"]).parent/"records"
            data=interval_results(plan,args.sha256,path,output)
        else:
            if (not args.receipt or not args.approval or sha(args.receipt)!=args.receipt_sha256
                    or sha(args.approval)!=args.approval_sha256):
                raise ValueError("Expected signed native controls and interval results")
            data=complete(plan,args.sha256,refs,read(args.receipt),read(args.approval),output)
            data.update(receipt_sha256=args.receipt_sha256,approval_sha256=args.approval_sha256)
        allowed(plan)
        save(target,data)
        print(target,sha(target),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("intervals","complete"),required=True)
    for key in ("plan","output","receipt","approval"):
        parser.add_argument("--"+key,type=Path,required=key in ("plan","output"))
    for key in ("sha256","receipt-sha256","approval-sha256"):
        parser.add_argument("--"+key,required=key=="sha256")
    entry(parser.parse_args())


if __name__=="__main__":
    main()
