"""Validate and time native five-worker streaming for the fixed trained residual vocal caller."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch

from . import bounded_residual_vocals as bounds, conditioned_callback_evaluation as callback
from . import conditioned_streaming_evaluation as streaming, parallel_residual_vocals as model, vocal_correction_shrinkage as shrink
from .joint_residual_training import read_audio
from .peer_readout_training import allowed, read, save, sha
from .vocal_symmetry_training import systems

SCHEMA = "native-vocal-workers-v1"
DELAYS = {"vocal_serial":3, "vocal_parallel":2, "vocal_pipeline":3}
MODES = tuple(DELAYS)


def prepare(p,digest,out):
    sdk = Path(p["sdk"])
    parts = Path(p["partitions"])
    manifest = read(parts/"manifest.json")
    if (manifest["parent_sha256"] != p["parallel_graphs"]["parent"]["sha256"]
            or any(sha(parts/x["path"]) != x["sha256"] for x in manifest["branches"])
            or sha(p["parallel_graphs"]["donor"]["path"]) != p["parallel_graphs"]["donor"]["sha256"]):
        raise ValueError("Changed primary or conditioned worker graphs")
    args = [p["compiler"],"-O3","-std=c++20","-pthread","-ffp-contract=off","-I"+str(sdk/"include"),p["native_source"],
            "-L"+str(sdk/"lib"),"-Wl,-rpath,"+str(sdk/"lib"),"-lonnxruntime","-ldl"]
    receipt = out/"native-build.json"
    exe = out/"conditioned-workers"
    if receipt.exists():
        old = read(receipt)
        if old["plan_sha256"] != digest or old["executable_sha256"] != sha(exe):
            raise ValueError("Changed compiled worker host")
        return
    with tempfile.TemporaryDirectory(dir=out) as temp:
        path = Path(temp)/"host"
        subprocess.run([*args,"-o",path],check=True)
        os.replace(path,exe)
    linked = subprocess.check_output(["ldd",exe],text=True)
    library = next(x for x in linked.splitlines() if "libonnxruntime.so.1 => " in x).split("=>",1)[1].strip().split()[0]
    if sha(library) != p["runtime_sha256"]:
        raise ValueError("Native host loaded another ORT library")
    save(receipt,dict(plan_sha256=digest,executable_sha256=sha(exe),runtime_sha256=sha(library),compiler_sha256=sha(p["compiler"]),
                      command=args,partitions_sha256=sha(parts/"manifest.json"),donor_sha256=p["parallel_graphs"]["donor"]["sha256"]))


def command(p,out,stage,mode,audio,frames,target,width):
    extra = [str(callback.WARM),str(callback.HOPS)] if stage == "timing" else []
    return [str(out/"conditioned-workers"),stage,mode,p["partitions"],str(audio),str(frames),str(p["teacher_gain"]),
            ",".join(map(str,p["cores"])),str(target),"1.26.0",*extra,str(width),p["parallel_graphs"]["donor"]["path"]]


def reference(p,wave):
    import onnxruntime as ort
    ref = p["vocal_schedule"]
    upstream = read(ref["plan"])
    base,info = streaming.session(Path(upstream["streaming_graph"]["onnx"]).parents[1],"second_pass")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.add_session_config_entry("mlas.disable_kleidiai","1")
    def session(path):
        return ort.InferenceSession(str(path),opts,providers=["CPUExecutionProvider"])
    donor = Path(p["parallel_graphs"]["donor"]["path"])
    gain = upstream["shrinkage"]
    serial = shrink.ShrinkageSession(base,info,session(donor),read(donor.with_suffix(".json")),read(gain["plan"]),
                                     gain["plan_sha256"],gain["checkpoint"],gain["checkpoint_sha256"],"constant")
    prim = model._Branch(session(Path(p["partitions"])/"vocals.onnx"))
    n = wave.shape[-1]
    chunks = []
    for at in range(0,n,128):
        x = wave[None,...,at:at+128]
        chunks.append((np.pad(x,((0,0),(0,0),(0,128-x.shape[-1]))),x.shape[-1]))
    zero = np.zeros((1,2,128),np.float32)
    anchors = [prim.run(x)[:,0] for x,_ in [*chunks,(zero,0)]]
    outputs = {}
    with model.ParallelSession.from_plan(ref["plan"],ref["plan_sha256"]) as parallel:
        for name,host,delay in (("serial",serial,3),("parallel",parallel,2)):
            blocks = [host.step(x,valid) for x,valid in [*chunks,*([(zero,0)]*delay)]]
            if np.any(blocks[:delay]):
                raise ArithmeticError("Unexpected pre-roll in reference model")
            outputs[name] = np.concatenate(blocks[delay:],-1)[0,...,:n]
    return outputs,np.concatenate(anchors[1:],-1)[...,:n]


def parity(p,digest,out):
    root = out/"parity"
    root.mkdir(exist_ok=True)
    tracks = systems(p,"cpu")[0]
    for i,item in enumerate(p["clips"]):
        allowed(p)
        record = root/f"{i:02}.json"
        if record.exists():
            old = read(record)
            if old["plan_sha256"] != digest or old["item"] != item:
                raise ValueError("Changed native parity addresses")
            continue
        n = 32739
        media = read_audio(tracks[item["id"]],item["offset"],p,set())
        wave = media["mixture"][...,:n].contiguous().numpy()
        refs,anchor = reference(p,wave)
        checks = {}
        identities = {}
        with tempfile.TemporaryDirectory(dir=out) as temp:
            audio,target = Path(temp)/"mix.bin",Path(temp)/"stems.bin"
            wave.tofile(audio)
            for mode in MODES:
                for width in callback.WIDTHS:
                    allowed(p)
                    subprocess.run(command(p,out,"parity",mode,audio,n,target,width),check=True)
                    blocks = np.fromfile(target,dtype=np.float32).reshape(-1,4,2,128)
                    aligned = blocks.transpose(1,2,0,3).reshape(4,2,-1)[...,:n]
                    role = "serial" if mode == "vocal_serial" else "parallel"
                    error = float(abs(aligned-refs[role]).max())
                    marker = sha(target)
                    if (error > 1e-4 or marker != identities.setdefault(role,marker)
                            or not np.array_equal(aligned[3],wave-((aligned[0]+aligned[1])+aligned[2]))):
                        raise ArithmeticError("Incorrect native vocal schedule, output closure or callback reblocking")
                    ratios = bounds.bound_ratios(torch.from_numpy(wave[None]),torch.from_numpy(anchor),torch.from_numpy(aligned[None,2]))
                    checks[f"{mode}-{width}"] = dict(frames=n,waveform_sha256=marker,peak=error,worst_vocal_ratios=ratios[0].tolist(),
                                                     exact_residual=True,reset_exact=True,alignment_samples=128*DELAYS[mode])
        save(record,dict(plan_sha256=digest,item=item,checks=checks))
        print("Native vocal parity",i+1,item["name"],flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("prepare","parity","timing","report"))
    ap.add_argument("--plan",required=True,type=Path)
    ap.add_argument("--sha256",required=True)
    ap.add_argument("--output",required=True,type=Path)
    a = ap.parse_args()
    p = read(a.plan)
    if (sha(a.plan)!=a.sha256 or p["schema"]!=SCHEMA or p["optimizer_updates"]!=0 or p["score_device"]!="cpu"
            or any(sha(f)!=h for f,h in (p["source_bindings"]|p["input_bindings"]).items())):
        raise ValueError("Changed native benchmark plan or source")
    if (os.environ.get("CUDA_VISIBLE_DEVICES")!="" or not set(p["cores"])<=os.sched_getaffinity(0)
            or len(set(p["physical_cores"]))!=6):
        raise RuntimeError("The six registered physical CPU cores are required for native inference")
    allowed(p)
    a.output.mkdir(parents=True,exist_ok=True)
    if a.stage == "prepare":
        prepare(p,a.sha256,a.output)
    elif a.stage == "parity":
        parity(p,a.sha256,a.output)
    elif a.stage == "timing":
        callback.timing(p,a.sha256,a.output,modes=MODES,arguments=lambda *v:command(v[0],v[1],"timing",*v[2:]))
    else:
        callback.report(p,a.sha256,a.output,schedules=MODES,delays=DELAYS)


if __name__ == "__main__":
    main()
