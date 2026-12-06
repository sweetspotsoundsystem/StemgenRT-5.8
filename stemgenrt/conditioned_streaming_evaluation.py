"""Verify actual conditioned ONNX waveforms and time complete host hops on the local CPU."""
import argparse
import os
from pathlib import Path
import platform
import tempfile
import time

import numpy as np
import torch

from . import conditioned_streaming_export as export
from . import drum_conditioned_bass as cascade, fader_null, independent_export, partial_drum_input
from .independent import IndependentStems
from .joint_residual_training import read_audio
from .joint_teacher_training import configure,runtime
from .peer_readout_training import allowed,read,save,sha
from .vocal_symmetry_training import systems

HOP=128
FRAMES=32768-29


def build_graphs(p,digest,out):
    folder=out/"graphs";folder.mkdir(exist_ok=True)
    for arm,ref in p["arms"].items():
        allowed(p);dest=folder/(arm+".onnx");record=folder/(arm+".json")
        if record.exists():
            item=read(record)
            if item["plan_sha256"]!=digest or sha(dest)!=item["graph"]["onnx_sha256"]:raise ValueError("Saved ONNX artifact differs")
            continue
        if dest.exists():
            # The digest receipt is written after promotion. Verify and finish a previously promoted graph.
            import onnx
            graph=onnx.load(str(dest));onnx.checker.check_model(graph,full_check=True)
            meta=json_from_graph(graph)
            if arm=="parent":
                if meta["child_weight_sha256"]!=p["peers"]:raise ValueError("Unexpected original model graph")
            elif meta["arm"]!=arm or meta["provenance"]!={"plan_sha256":ref["plan_sha256"],"checkpoint_sha256":ref["checkpoint_sha256"]}:
                raise ValueError("Unbound conditioned export")
            info=meta|dict(onnx_sha256=sha(dest),bytes=dest.stat().st_size)
        elif arm=="parent":
            peers=fader_null.peer_models(systems(p,"cpu"));model=IndependentStems(**dict(peers.items())).eval()
            with tempfile.TemporaryDirectory(dir=folder,prefix="parent-export-") as tmp:
                local=Path(tmp)/"parent.onnx";info=independent_export.export_fp32(model,local);os.link(local,dest)
        else:
            info=export.from_checkpoint(ref["plan_path"],ref["plan_sha256"],ref["checkpoint_path"],ref["checkpoint_sha256"],dest)
        save(record,dict(plan_sha256=digest,graph=info));print("graph",arm,info["bytes"],flush=True)


def json_from_graph(graph):
    import json
    return json.loads(next(x.value for x in graph.metadata_props if x.key=="stemgenrt.experimental"))


def session(out,arm):
    import onnxruntime as ort
    record=read(out/"graphs"/(arm+".json"))["graph"];f=out/"graphs"/(arm+".onnx")
    if sha(f)!=record["onnx_sha256"]:raise ValueError("Graph checksum changed")
    opts=ort.SessionOptions();opts.intra_op_num_threads=opts.inter_op_num_threads=1;opts.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    opts.add_session_config_entry("mlas.disable_kleidiai","1")
    return ort.InferenceSession(str(f),opts,providers=["CPUExecutionProvider"]),record


def initial(info,arm):
    return [np.zeros(shape,np.float32) for shape in info["interface"]["input_shapes"][(1 if arm=="parent" else 2):]]


def hop(ort,info,arm,chunk,valid,state):
    inputs=[chunk,*state] if arm=="parent" else [chunk,np.array([valid],dtype=np.float32),*state]
    return ort.run(None,dict(zip(info["interface"]["input_names"],inputs,strict=True)))


def ort_file(ort,info,arm,wave):
    state=initial(info,arm);first=None;blocks=[];n=wave.shape[-1];pad=(-n)%HOP
    steps=list(np.split(np.pad(wave,((0,0),(0,0),(0,pad))), (n+pad)//HOP,axis=-1))
    delay=info["graph_alignment_samples"]//HOP;steps.extend([np.zeros((1,2,HOP),np.float32)]*delay)
    for j,chunk in enumerate(steps):
        valid=max(0,min(HOP,n-j*HOP));result=hop(ort,info,arm,chunk,valid,state)
        if first is None:first=result
        blocks.append(result[0]);state=result[1:]
    again=hop(ort,info,arm,steps[0],min(HOP,n),initial(info,arm))
    if not all(np.array_equal(a,b) for a,b in zip(again,first,strict=True)):raise ArithmeticError("Transport reset differs")
    invalid=float(np.max(abs(np.stack(blocks[:delay]))))
    if arm!="parent" and invalid!=0.:raise ArithmeticError("Conditioned pre-roll must be silent")
    return np.concatenate(blocks[delay:],-1)[...,:n],invalid


@torch.inference_mode()
def direct(net,mix,arm,gain,device,block):
    call=lambda name,x:cascade.stream(net[name],x,device,block=block)
    drums=call("drums",mix);vocals=call("vocals",mix)
    if arm=="input":
        gate=cascade.activity(mix,drums,device);bass=call("bass",partial_drum_input.reduced_input(mix,drums,gate,gain))
    else:
        bass=call("bass",mix)
        if arm=="second_pass":
            gate=cascade.activity(mix,bass,device)
            bass=bass+gain*gate[:,None]*(call("bass",mix-drums)-bass)
    return torch.stack((drums,bass,vocals,mix-((drums+bass)+vocals)),1).numpy()


def verify(p,digest,out):
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("The registered GPU reference is unavailable")
    configure(p["seed"],"cuda")
    if runtime("cuda")!=p["training_runtime"]:raise ValueError("Changed reference runtime")
    children=systems(p,"cuda");net=fader_null.peer_models(children);folder=out/"waveforms";folder.mkdir(exist_ok=True)
    for arm in p["arms"]:
        ort,info=session(out,arm);gain=float(info.get("gain",0))
        for index,item in enumerate(p["clips"]):
            allowed(p);f=folder/f"{arm}-{index:02}.json"
            if f.exists():
                row=read(f)
                if row["plan_sha256"]!=digest or row["graph_sha256"]!=info["onnx_sha256"] or row["item"]!=item:raise ValueError("Different waveform receipt")
                continue
            src=read_audio(children[0][item["id"]],item["offset"],p,set())
            mix=src["mixture"][None,...,:FRAMES].contiguous();truth=src["bass"][None,...,:FRAMES].numpy().astype(np.float64)
            graph,invalid=ort_file(ort,info,arm,mix.numpy())
            literal=direct(net,mix,arm,gain,"cuda",HOP);long=direct(net,mix,arm,gain,"cuda",cascade.BLOCK)
            db=lambda x:float(10*np.log10(max(1e-24,np.square(truth).sum())/max(1e-24,np.square(x[:,1]-truth).sum())))
            closer=mix.numpy()-((graph[:,0]+graph[:,1])+graph[:,2])
            if not np.array_equal(graph[:,3],closer) or not np.isfinite(graph).all():raise ArithmeticError("Export lost exact residual or finite audio")
            def difference(a,b):
                delta=a.astype(np.float64)-b
                return dict(peak=float(abs(delta).max()),rms=float(np.sqrt(np.mean(delta**2))),bass_sdr_delta=db(a)-db(b))
            against= difference(graph,literal)
            save(f,dict(plan_sha256=digest,graph_sha256=info["onnx_sha256"],item=item,frames=FRAMES,graph_alignment_samples=info["graph_alignment_samples"],
                arm=arm,invalid_preroll_peak=invalid,reset_exact=True,residual_exact=True,gpu="cuda:0",literal=against,whole_block=difference(graph,long),
                graph_bass_db=db(graph),reference_bass_db=db(literal),qualifies=against["peak"]<=1e-3 and abs(against["bass_sdr_delta"])<=.05))
            print("wave",arm,index+1,against,flush=True)
        del ort


def timing(p,digest,out):
    import onnxruntime as ort
    if not hasattr(os,"sched_setaffinity"):raise RuntimeError("This benchmark requires its registered Linux core affinity")
    active=sorted(os.sched_getaffinity(0));cpu=active[len(active)//2];os.sched_setaffinity(0,{cpu})
    names=list(p["arms"]);models={name:session(out,name) for name in names}
    # Input decoding and model construction are outside all timed sections.
    child=systems(p,"cpu");item=p["clips"][0];src=read_audio(child[0][item["id"]],item["offset"],p,set())
    waves=[v.contiguous().numpy() for v in src["mixture"][None,...,:256*HOP].split(HOP,-1)]
    states={name:initial(info,name) for name,(_,info) in models.items()};results={k:[] for k in names}
    for name,(sess,info) in models.items():
        for w in waves[:128]:states[name]=hop(sess,info,name,w,HOP,states[name])[1:]
    for round_ in range(3):
        for name in names[round_:]+names[:round_]:
            allowed(p);sess,info=models[name];samples=[]
            for w in waves:
                then=time.perf_counter_ns();answer=hop(sess,info,name,w,HOP,states[name]);states[name]=answer[1:];samples.append(time.perf_counter_ns()-then)
            results[name].append(samples)
    stats={}
    for name,rows in results.items():
        ms=np.array(rows,dtype=np.float64).ravel()/1e6;quantiles=np.percentile(ms,[50,95,99])
        stats[name]=dict(median_ms=float(quantiles[0]),p95_ms=float(quantiles[1]),p99_ms=float(quantiles[2]),max_ms=float(ms.max()),
                         over_deadline=int((ms>1000*HOP/44100).sum()),hops=len(ms))
    proc=Path("/proc/cpuinfo").read_text().splitlines();cpu_name=next((n.split(":",1)[1].strip() for n in proc if n.startswith("model name")),platform.processor())
    save(out/"timing.json",dict(plan_sha256=digest,stats=stats,samples_ns=results,cpu=cpu_name,pinned_core=cpu,available_cores=active,
        provider="CPUExecutionProvider",session_threads=1,platform=platform.platform(),ort=ort.__version__,deadline_ms=1000*HOP/44100,load_average=list(os.getloadavg())))
    print("host timing",stats,flush=True)


def report(p,digest,out):
    saved={};arms={}
    for name in p["arms"]:
        entries=[]
        for i,item in enumerate(p["clips"]):
            f=out/"waveforms"/f"{name}-{i:02}.json";x=read(f)
            if x["plan_sha256"]!=digest or x["item"]!=item:raise ValueError("Incomplete physical waveform results")
            saved[f.name]=sha(f);entries.append(x)
        arms[name]=dict(graph_sha256=entries[0]["graph_sha256"],frames=sum(v["frames"] for v in entries),alignment_samples=entries[0]["graph_alignment_samples"],
            peak=max(v["literal"]["peak"] for v in entries),max_abs_sdr_delta=max(abs(v["literal"]["bass_sdr_delta"]) for v in entries),
            whole_block_peak=max(v["whole_block"]["peak"] for v in entries),whole_block_max_abs_sdr_delta=max(abs(v["whole_block"]["bass_sdr_delta"]) for v in entries),
            qualifies=all(v["qualifies"] and v["reset_exact"] and v["residual_exact"] for v in entries))
    bench=read(out/"timing.json")
    if bench["plan_sha256"]!=digest or set(bench["stats"])!=set(arms):raise ValueError("Incomplete target measurements")
    save(out/"result.json",dict(plan_sha256=digest,arms=arms,timing=bench["stats"],timing_sha256=sha(out/"timing.json"),waveforms=saved,
        local_cpu=bench["cpu"],deadline_ms=bench["deadline_ms"],apple_timing=False))
    print(arms,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("stage",choices=("export","verify","timing","report"))
    cli.add_argument("--plan",required=True,type=Path);cli.add_argument("--sha256",required=True);cli.add_argument("--output",required=True,type=Path)
    a=cli.parse_args();p=read(a.plan)
    if sha(a.plan)!=a.sha256 or p["schema"]!="conditioned-streaming-deployment-v1" or any(sha(f)!=v for f,v in (p["source_bindings"]|p["input_bindings"]).items()):
        raise ValueError("Changed streaming deployment registration, bindings or recordings")
    allowed(p);a.output.mkdir(parents=True,exist_ok=True)
    {"export":build_graphs,"verify":verify,"timing":timing,"report":report}[a.stage](p,a.sha256,a.output)

if __name__=="__main__":main()
