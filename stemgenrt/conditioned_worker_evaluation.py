"""Prepare, verify and time the native parallel host against the saved conditioned ONNX graph."""
import argparse
import csv
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile

import numpy as np

from . import conditioned_streaming_evaluation as streaming
from .joint_residual_training import read_audio
from .partition_independent import partition_model
from .peer_readout_training import allowed,read,save,sha
from .vocal_symmetry_training import systems

MODES=("parent","serial","dependency","pipeline")
DELAYS=dict(parent=1,serial=2,dependency=2,pipeline=3)


def prepare(p,digest,out):
    root=Path(p["sdk"]);program=out/"conditioned-workers";parts=out/"partitions";receipt=out/"native-build.json"
    if receipt.is_file():
        prior=read(receipt)
        if prior["plan_sha256"]!=digest or sha(program)!=prior["executable_sha256"] or sha(parts/"manifest.json")!=prior["partitions_sha256"]:raise ValueError("Changed native build")
        return
    if not parts.exists():
        with tempfile.TemporaryDirectory(dir=out,prefix="workers-partitions-") as tmp:
            path=Path(tmp)/"partitions";partition_model(p["parent_graph"],path);path.rename(parts)
    part=read(parts/"manifest.json")
    if part["parent_sha256"]!=sha(p["parent_graph"]) or len(part["branches"])!=3 or any(sha(parts/r["path"])!=r["sha256"] for r in part["branches"]):raise ValueError("Incorrect partition identity")
    cmd=[p["compiler"],"-O3","-std=c++20","-pthread","-ffp-contract=off","-I"+str(root/"include"),p["native_source"],
         "-L"+str(root/"lib"),"-Wl,-rpath,"+str(root/"lib"),"-lonnxruntime","-ldl"]
    with tempfile.TemporaryDirectory(dir=out,prefix="workers-build-") as tmp:
        new=Path(tmp)/"host";subprocess.run([*cmd,"-o",new],check=True);os.replace(new,program)
    resolved=subprocess.check_output(["ldd",program],text=True)
    runtime_line=next(line for line in resolved.splitlines() if "libonnxruntime.so.1 => " in line)
    library=Path(runtime_line.split("=>",1)[1].split()[0]).resolve()
    if sha(library)!=p["runtime_sha256"]:raise ValueError("Native binary loaded a different ORT")
    save(receipt,dict(plan_sha256=digest,compiler_sha256=sha(p["compiler"]),executable_sha256=sha(program),command=cmd,
         library_sha256=sha(library),partitions_sha256=sha(parts/"manifest.json"),branch_sha256={v["source"]:v["sha256"] for v in part["branches"]}))
    print("Verified compiler, runtime and three frozen partitions",flush=True)


def arguments(p,out,stage,mode,audio,frames,dest):
    return [str(out/"conditioned-workers"),stage,mode,str(out/"partitions"),str(audio),str(frames),str(p["blend"]),
            ",".join(str(i) for i in p["cores"]),str(dest),"1.26.0"]


def check_machine(p):
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="":raise ValueError("This inference benchmark runs on CPU only")
    available=os.sched_getaffinity(0)
    if not set(p["cores"])<=available or len(set(p["physical_cores"]))!=5:raise ValueError("The registered physical cores are unavailable")


def parity(p,digest,out):
    check_machine(p);prior=Path(p["graph_records"]);children=systems(p,"cpu");folder=out/"parity";folder.mkdir(exist_ok=True)
    references={k:streaming.session(prior,k) for k in ("parent","second_pass")}
    for i,item in enumerate(p["clips"]):
        allowed(p);f=folder/f"{i:02}.json"
        if f.is_file():
            r=read(f)
            if r["plan_sha256"]!=digest or r["item"]!=item:raise ValueError("Stale native host comparison")
            continue
        wave=read_audio(children[0][item["id"]],item["offset"],p,set())
        n=32768-29;mix=wave["mixture"][...,:n].contiguous().numpy();bass=wave["bass"][...,:n].numpy().astype("float64")
        expected={k:streaming.ort_file(session,info,k,mix[None])[0][0] for k,(session,info) in references.items()};rows={}
        with tempfile.TemporaryDirectory(dir=out,prefix="worker-wave-") as tmp:
            root=Path(tmp);audio=root/"wave.bin";mix.tofile(audio)
            for mode in MODES:
                allowed(p);dest=root/(mode+".bin");subprocess.run(arguments(p,out,"parity",mode,audio,n,dest),check=True)
                packed=np.fromfile(dest,dtype=np.float32).reshape(-1,4,2,128)
                v=packed.transpose(1,2,0,3).reshape(4,2,-1)[...,:n];ref=expected["parent" if mode=="parent" else "second_pass"]
                if not np.array_equal(v[3],mix-((v[0]+v[1])+v[2])) or not np.isfinite(v).all():raise ArithmeticError("Incorrect real host closure")
                diff=v.astype("float64")-ref;peak=float(abs(diff).max());sdr=float(10*np.log10(max(1e-24,np.square(ref[1]-bass).sum())/max(1e-24,np.square(v[1]-bass).sum())))
                rows[mode]=dict(peak=peak,rms=float(np.sqrt(np.mean(diff*diff))),bass_sdr_delta=sdr,qualifies=peak<=1e-4 and abs(sdr)<=.02,
                    waveform_sha256=sha(dest),alignment_samples=DELAYS[mode]*128,reset_exact=True,residual_exact=True)
        save(f,dict(plan_sha256=digest,frames=n,item=item,modes=rows));print("parity",i+1,{k:v["peak"] for k,v in rows.items()},flush=True)


def run_timings(p,digest,out):
    check_machine(p);folder=out/"timings";folder.mkdir(exist_ok=True)
    item=p["clips"][0];track=systems(p,"cpu")[0][item["id"]]
    frames=(128+1024)*128;wave=read_audio(track,item["offset"],p,set())["mixture"][...,:frames].contiguous().numpy()
    with tempfile.TemporaryDirectory(dir=out,prefix="worker-audio-") as tmp:
        audio=Path(tmp)/"recorded.bin";wave.tofile(audio)
        for epoch in range(3):
            ordered=MODES[epoch:]+MODES[:epoch]
            for mode in ordered:
                allowed(p);meta=folder/f"{epoch}-{mode}.json";dest=folder/f"{epoch}-{mode}.csv"
                if meta.is_file():
                    r=read(meta)
                    if r["plan_sha256"]!=digest or r["csv_sha256"]!=sha(dest):raise ValueError("Incorrect saved timing round")
                    continue
                pending=Path(tmp)/"trace.csv"
                cmd=arguments(p,out,"timing",mode,audio,frames,pending)+["128","1024"];subprocess.run(cmd,check=True)
                examine(pending);os.replace(pending,dest)
                save(meta,dict(plan_sha256=digest,round=epoch,mode=mode,csv_sha256=sha(dest),cpu_ids=p["cores"],load_average=list(os.getloadavg())))
                print("timing",epoch+1,mode,flush=True)


def examine(path):
    with Path(path).open() as stream:
        rows=[list(map(int,(x["start_late_ns"],x["work_ns"],x["completion_ns"]))) for x in csv.DictReader(stream)]
    samples=np.array(rows,dtype=np.int64)
    if samples.shape!=(1024,3) or np.any(samples[:,1]<=0) or not np.array_equal(samples[:,0]+samples[:,1],samples[:,2]):raise ValueError("Incomplete timed hop trace")
    return samples


def summary(p,digest,out):
    results={};files={};checks={};budget=128000/44100
    for mode in MODES:
        samples=[]
        for j in range(3):
            csvfile=out/"timings"/f"{j}-{mode}.csv";meta=read(csvfile.with_suffix(".json"))
            if meta["plan_sha256"]!=digest or meta["csv_sha256"]!=sha(csvfile):raise ValueError("Invalid timing round")
            files[csvfile.name]=sha(csvfile);samples.append(examine(csvfile))
        arr=np.concatenate(samples)/1e6;d={}
        for i,name in enumerate(("lateness","work","completion")):
            vals=arr[:,i];qs=np.percentile(vals,[50,95,99])
            d[name]=dict(median_ms=float(qs[0]),p95_ms=float(qs[1]),p99_ms=float(qs[2]),max_ms=float(vals.max()),over_deadline=int((vals>budget).sum()))
        records=[]
        for i,item in enumerate(p["clips"]):
            f=out/"parity"/f"{i:02}.json";v=read(f)
            if v["plan_sha256"]!=digest or v["item"]!=item:raise ValueError("Incomplete physical comparison")
            files[f.name]=sha(f);records.append(v["modes"][mode])
        d.update(samples=len(arr),alignment_samples=DELAYS[mode]*128,peak=max(x["peak"] for x in records),max_abs_sdr_delta=max(abs(x["bass_sdr_delta"]) for x in records))
        parity=all(v["qualifies"] and v["reset_exact"] and v["residual_exact"] for v in records)
        checks[mode]=dict(parity=parity,local_p99_deadline=parity and d["completion"]["p99_ms"]<budget);results[mode]=d
    save(out/"result.json",dict(plan_sha256=digest,files=files,build_sha256=sha(out/"native-build.json"),modes=results,criteria=checks,
        cpu=p["cpu_name"],cores=p["cores"],physical_cores=p["physical_cores"],platform=platform.platform(),deadline_ms=budget,target_mac=False,optimizer_updates=0))
    print("native schedules",checks,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("stage",choices=("prepare","parity","timing","report"))
    cli.add_argument("--plan",type=Path,required=True);cli.add_argument("--sha256",required=True);cli.add_argument("--output",type=Path,required=True)
    a=cli.parse_args();p=read(a.plan)
    if sha(a.plan)!=a.sha256 or p["schema"]!="conditioned-parallel-workers-v1" or any(sha(f)!=h for f,h in (p["source_bindings"]|p["input_bindings"]).items()):
        raise ValueError("Changed host experiment source or input")
    allowed(p);check_machine(p);a.output.mkdir(parents=True,exist_ok=True)
    {"prepare":prepare,"parity":parity,"timing":run_timings,"report":summary}[a.stage](p,a.sha256,a.output)

if __name__=="__main__":main()
