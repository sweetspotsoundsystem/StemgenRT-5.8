"""Measure native callback deadlines at three actual host buffer sizes."""
import argparse
import csv
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import soundfile as sf

from . import conditioned_worker_evaluation as native
from .joint_residual_training import read_audio
from .peer_readout_training import allowed,read,save,sha
from .vocal_symmetry_training import systems

MODES=("parent","dependency","pipeline")
WIDTHS=(1,2,4)
ROUNDS=5
WARM=128
HOPS=2048


def order(epoch,modes=MODES):
    options=[(mode,width) for width in WIDTHS for mode in modes]
    shift=(4*epoch)%len(options)
    ordered=options[shift:]+options[:shift]
    return ordered if epoch%2==0 else ordered[::-1]


def trace(f,width):
    with Path(f).open() as stream:
        rows=[[int(x[c]) for c in ("start_late_ns","work_ns","completion_ns")] for x in csv.DictReader(stream)]
    a=np.asarray(rows,dtype=np.int64)
    if a.shape!=(HOPS//width,3) or (a[:,1]<=0).any() or not np.array_equal(a[:,0]+a[:,1],a[:,2]):
        raise ValueError("Incomplete real callback timing trace")
    return a


def describe(rounds,width):
    budget=128000*width/44100
    pooled=np.concatenate(rounds).astype("float64")/1e6
    report={}
    for i,k in enumerate(("lateness","work","completion")):
        col=pooled[:,i];median,p95,p99=np.quantile(col,[.50,.95,.99])
        report[k]=dict(median_ms=float(median),p95_ms=float(p95),p99_ms=float(p99),max_ms=float(col.max()),misses=int((col>budget).sum()))
    per=[float(np.quantile(r[:,2],.99)/1e6) for r in rounds]
    return dict(**report,round_p99_ms=per,deadline_ms=budget,callbacks=len(pooled),
        pooled_and_rounds_within_deadline=max([report["completion"]["p99_ms"],*per])<budget)


def parity(p,digest,out):
    folder=out/"parity";folder.mkdir(exist_ok=True);reference=Path(p["original_workers"])
    tracks=systems(p,"cpu")[0]
    for index,item in enumerate(p["clips"]):
        allowed(p);record=folder/f"{index:02}.json"
        if record.exists():
            cached=read(record)
            if cached["plan_sha256"]!=digest or cached["item"]!=item:raise ValueError("Wrong callback parity receipt")
            continue
        old=reference/"parity"/f"{index:02}.json";expected=read(old)
        if sha(old)!=p["input_bindings"][str(old)] or expected["item"]!=item:raise ValueError("Wrong exact reference output")
        n=32739;media=read_audio(tracks[item["id"]],item["offset"],p,set())
        wave=media["mixture"][...,:n].contiguous().numpy();results={}
        with tempfile.TemporaryDirectory(dir=out,prefix="callback-parity-") as tmp:
            path=Path(tmp);audio=path/"input.bin";wave.tofile(audio)
            for mode in MODES:
                for width in WIDTHS:
                    allowed(p);dest=path/"stems.bin";cmd=native.arguments(p,out,"parity",mode,audio,n,dest)+[str(width)]
                    subprocess.run(cmd,check=True)
                    data=np.fromfile(dest,dtype=np.float32).reshape(-1,4,2,128).transpose(1,2,0,3).reshape(4,2,-1)[...,:n]
                    if sha(dest)!=expected["modes"][mode]["waveform_sha256"] or not np.array_equal(data[3],wave-((data[0]+data[1])+data[2])):
                        raise ArithmeticError("Physical callback outputs differ from the verified hop schedule")
                    results[f"{mode}-{width}"]=dict(frames=n,waveform_sha256=sha(dest),exact_residual=True,reset_exact=True,alignment_samples=native.DELAYS[mode]*128)
        save(record,dict(plan_sha256=digest,item=item,checks=results));print("parity",index+1,item["name"],flush=True)


def host_load():
    pressure=Path("/proc/pressure/cpu")
    return dict(load_average=os.getloadavg(),cpu_pressure=pressure.read_text().strip() if pressure.exists() else None)


def timing_arguments(p,out,mode,audio,frames,pending,width):
    return native.arguments(p,out,"timing",mode,audio,frames,pending)+[str(WARM),str(HOPS),str(width)]


def timing(p,digest,out,*,modes=MODES,arguments=timing_arguments):
    folder=out/"timings";folder.mkdir(exist_ok=True)
    tracks=systems(p,"cpu")[0];frames=(WARM+HOPS)*128
    with tempfile.TemporaryDirectory(dir=out,prefix="callback-raw-") as tmp:
        work=Path(tmp);audio=work/"input.bin"
        for epoch in range(ROUNDS):
            item=p["clips"][epoch%len(p["clips"])];ref=tracks[item["id"]].files["mixture"]
            if sha(ref.path)!=ref.sha256:raise ValueError("Changed real timing recording")
            with sf.SoundFile(ref.path) as h:
                h.seek(item["offset"]);wave=h.read(frames,dtype="float32",always_2d=True)
            if wave.shape!=(frames,2):raise ValueError("Real native callback recording is too short")
            np.ascontiguousarray(wave.T).tofile(audio)
            for mode,width in order(epoch,modes):
                allowed(p);dest=folder/f"{epoch}-{mode}-{width}.csv";meta=dest.with_suffix(".json")
                if meta.exists():
                    old=read(meta)
                    if old["plan_sha256"]!=digest or sha(dest)!=old["csv_sha256"]:raise ValueError("Changed completed callback round")
                    continue
                pending=work/"trace.csv";before=host_load()
                cmd=arguments(p,out,mode,audio,frames,pending,width)
                subprocess.run(cmd,check=True);after=host_load();trace(pending,width);os.replace(pending,dest)
                save(meta,dict(plan_sha256=digest,round=epoch,mode=mode,block_hops=width,clip=item["id"],input_sha256=sha(audio),cpu_ids=p["cores"],
                    csv_sha256=sha(dest),before=before,after=after))
                print("callback",epoch+1,mode,width*128,flush=True)


def report(p,digest,out,*,schedules=MODES,delays=native.DELAYS):
    files={};modes={};parities={}
    for i,item in enumerate(p["clips"]):
        f=out/"parity"/f"{i:02}.json";d=read(f)
        if d["item"]!=item or d["plan_sha256"]!=digest:raise ValueError("Missing callback parity clip")
        files["parity/"+f.name]=sha(f)
        for key,entry in d["checks"].items():parities.setdefault(key,[]).append(entry)
    for mode in schedules:
        modes[mode]={}
        for width in WIDTHS:
            rows=[]
            for epoch in range(ROUNDS):
                f=out/"timings"/f"{epoch}-{mode}-{width}.csv";meta=read(f.with_suffix(".json"))
                if meta["plan_sha256"]!=digest or sha(f)!=meta["csv_sha256"]:raise ValueError("Incomplete callback measurement")
                files["timings/"+f.name]=sha(f);rows.append(trace(f,width))
            summary=describe(rows,width);checks=parities[f"{mode}-{width}"]
            exact=len(checks)==len(p["clips"]) and all(r["reset_exact"] and r["exact_residual"] and r["alignment_samples"]==delays[mode]*128 for r in checks)
            summary.update(parity=exact,local_p99_pass=exact and summary["pooled_and_rounds_within_deadline"],zero_misses=summary["completion"]["misses"]==0,
                    hop_samples=128,callback_samples=width*128,graph_alignment_samples=delays[mode]*128)
            modes[mode][str(width*128)]=summary
    save(out/"result.json",dict(plan_sha256=digest,modes=modes,files=files,rounds=ROUNDS,measured_hops_per_mode_size=ROUNDS*HOPS,build_sha256=sha(out/"native-build.json"),
            cpu=p["cpu_name"],cpu_ids=p["cores"],target_mac=False,physical_daw=False,optimizer_updates=0))
    print("Callback p99 qualifications",{mode:[k for k,v in sizes.items() if v["local_p99_pass"]] for mode,sizes in modes.items()},flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("stage",choices=("prepare","parity","timing","report"));cli.add_argument("--plan",type=Path,required=True)
    cli.add_argument("--sha256",required=True);cli.add_argument("--output",type=Path,required=True)
    a=cli.parse_args();p=read(a.plan)
    if p["schema"]!="callback-block-timing-v1" or sha(a.plan)!=a.sha256 or any(sha(f)!=h for f,h in (p["source_bindings"]|p["input_bindings"]).items()):raise ValueError("Changed callback experiment")
    allowed(p);native.check_machine(p);a.output.mkdir(parents=True,exist_ok=True)
    {"prepare":native.prepare,"parity":parity,"timing":timing,"report":report}[a.stage](p,a.sha256,a.output)


if __name__=="__main__":main()
