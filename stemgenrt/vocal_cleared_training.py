"""Fit joint vocal-removal and Bass-output gains on GPU and evaluate complete held songs."""
import argparse
import os
from pathlib import Path

import torch

from . import drum_conditioned_training as shared, fader_null, checkpoint, vocal_cleared_bass as model
from . import reciprocal_training as reciprocal
from .bandwise_drum_blend import teacher_gain
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, record_lock, save, sha
from .vocal_symmetry_training import systems


def fitting_measure(peers, mix, refs, device, start):
    signals=model.signals(peers,mix,device,model.SETTINGS,refs["vocals"])
    return shared.score_directions(signals,mix,refs,device,start)


def select_checkpoint(p,digest,out,replay):
    ep=read(out/"endpoint.json")
    path=out/"calibration.pt"
    if ep["plan_sha256"]!=digest or ep["checkpoint_sha256"]!=sha(path):
        raise ValueError("Changed input-fraction calibration")
    from .drum_conditioned_bass import calibrated
    fits=calibrated(p,path,sha(path),"cuda",plan_sha256=digest,expected_schema=model.SCHEMA,expected_arms=tuple(model.SETTINGS))
    make=lambda values:torch.tensor(values,dtype=torch.float64,device="cuda")
    chosen,risks=model.select(make(ep["linear"]),make(ep["quadratic"]),torch.stack(list(fits.values())))
    parameters={arm:torch.stack((make(model.SETTINGS[key][1]),fits[key])).cpu() for arm,key in chosen.items()}
    state=checkpoint.state_sha256(parameters)
    dest=out/"selection.pt"
    if replay or dest.is_file():
        saved=torch.load(dest,map_location="cpu",weights_only=True)
        if saved["state_sha256"]!=state or saved["calibration_sha256"]!=sha(path) or saved["plan_sha256"]!=digest:
            raise ValueError("Nested input/output fit did not reproduce")
    else:
        checkpoint._atomic_save(dest,dict(schema=model.SCHEMA,device="cuda:0",plan_sha256=digest,runtime=p["training_runtime"],
            peers=p["peers"],teacher=p["teacher"],parameters=parameters,state_sha256=state,calibration_sha256=sha(path)))
    result=dict(plan_sha256=digest,device="cuda:0",endpoint_sha256=sha(out/"endpoint.json"),checkpoint_sha256=sha(dest),
                chosen=chosen,parameters={k:v.tolist() for k,v in parameters.items()},risks=dict(zip(model.SETTINGS,risks.tolist(),strict=True)))
    if replay:
        if read(out/"selection.json")!=result:
            raise ArithmeticError("CUDA selection differs after recovery")
        save(out/"selection-recovery.json",dict(plan_sha256=digest,selection_sha256=sha(out/"selection.json"),identical=True))
    else:
        save(out/"selection.json",result)
    print("GPU selection",result["parameters"],flush=True)


def assess(p,digest,out,children,label):
    peers=fader_null.peer_models(children)
    device=next(peers.parameters()).device
    selected=read(out/"selection.json")
    settings,weights=model.load_selection(p,out/"selection.pt",selected["checkpoint_sha256"],digest,device)
    settings["teacher"]=("full_voice",0.)
    weights["teacher"]=torch.tensor(teacher_gain(p,device),dtype=torch.float64,device=device)
    def evaluate(mix,refs,start):
        signals=model.signals(peers,mix,device,settings,refs["vocals"])
        return shared.score_directions(signals,mix,refs,device,start,weights)
    reciprocal.score_panel(p,digest,out,children,label,device,evaluate)


def report(p, digest, out):
    ep = out / "endpoint.json"
    end = read(ep)
    if end["plan_sha256"] != digest or end["checkpoint_sha256"] != sha(out / "calibration.pt"):
        raise ValueError("Changed vocal-cleared calibration")
    sel=read(out/"selection.json")
    if sel["endpoint_sha256"]!=sha(ep) or sel["checkpoint_sha256"]!=sha(out/"selection.pt"):
        raise ValueError("Changed vocal-cleared selection")
    candidates=model.CANDIDATES
    comparisons=[(arm,base) for arm in (*candidates,*model.CONTROLS) for base in ("parent","teacher")]
    comparisons.extend([("upper_voice","full_voice"),("teacher","parent")])
    panels, intervals, files, coverage = {}, {}, {}, {}
    for label in ("development", "transfer"):
        docs = []
        for i,item in enumerate(p[label]):
            f = out / label / f"{i:03}.json"
            row = read(f)
            if row["item"] != item or row["plan_sha256"] != digest or row["endpoint_sha256"] != sha(ep) or row["device"] != "cuda:0":
                raise ValueError("Incomplete paired vocal-cleared assessment")
            docs.append(row)
            files[label + "/" + f.name] = sha(f)
        panels[label] = {a + "_vs_" + b: reciprocal.summarize(docs,a,b,p["seed"]) for a,b in comparisons}
        intervals[label] = {a:reciprocal.adjusted_artist_interval(docs, a, "teacher", "bass", p["seed"], len(candidates)) for a in candidates}
        coverage[label] = dict(songs=len(docs), frames=sum(v["song"]["frames"] for v in docs))
    def ge(tab,k,val):
        return tab[k]["mean"] is not None and tab[k]["mean"] >= val
    criteria = {}
    for arm in candidates:
        tab = panels["transfer"][arm + "_vs_teacher"]
        bass_lower=intervals["transfer"][arm][0]
        criteria[arm]=dict(bass=ge(tab,"bass",.05) and bass_lower is not None and bass_lower>0,
            other=ge(tab,"other",-.025),four=ge(tab,"four_stems",.012),solo=ge(tab,"solo",-.10),absent=ge(tab,"absent",-.10),
            original=ge(panels["transfer"][arm+"_vs_parent"],"bass",.10),development=ge(panels["development"][arm+"_vs_teacher"],"bass",0))
    passed = {k:all(v.values()) for k,v in criteria.items()}
    save(out / "result.json",dict(plan_sha256=digest,endpoint_sha256=sha(ep),fit_device=end["device"],files=files,panels=panels,
            coverage=coverage,selection_sha256=sha(out/"selection.json"),bass_intervals=intervals,criteria=criteria,qualified_arms=passed,qualifies=any(passed.values())))
    print("Vocal-cleared Bass decisions",passed,flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("fit","replay","score","report","export"))
    cli.add_argument("--plan",type=Path,required=True)
    cli.add_argument("--sha256",required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--panel",choices=("development","transfer"))
    cli.add_argument("--arm",choices=model.DEPLOYABLE)
    cli.add_argument("--onnx",type=Path)
    a=cli.parse_args()
    p=read(a.plan)
    if (sha(a.plan)!=a.sha256 or p["schema"]!=model.SCHEMA or p["fit_device"]!="cuda" or tuple(p["objective"]["arms"])!=model.CANDIDATES or tuple(p["objective"]["levels"])!=model.LEVELS
            or (a.stage=="score")!=(a.panel is not None) or (a.stage=="export")!=(a.arm is not None)
            or (a.stage=="export")!=(a.onnx is not None) or any(sha(f)!=h for f,h in (p["source_bindings"]|p["input_bindings"]).items())):
        raise ValueError("Changed vocal-cleared plan, inputs or stage")
    allowed(p)
    a.output.mkdir(exist_ok=True, parents=True)
    if a.stage=="report":
        report(p,a.sha256,a.output)
        return
    if a.stage=="export":
        from .conditioned_streaming_export import export_fp32
        ep=read(a.output/"selection.json")
        settings,blends=model.load_selection(p,a.output/"selection.pt",ep["checkpoint_sha256"],a.sha256,"cpu")
        peers=fader_null.peer_models(systems(p,"cpu"))
        export_fp32(peers,a.arm,float(blends[a.arm]),a.onnx,dict(plan_sha256=a.sha256,checkpoint_sha256=ep["checkpoint_sha256"]),
                    vocal_fraction=settings[a.arm][1])
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("The registered training GPU is unavailable")
    configure(p["seed"],"cuda")
    if runtime("cuda")!=p["training_runtime"]:
        raise ValueError("Changed training runtime")
    children=systems(p,"cuda")
    if a.stage=="score":
        assess(p,a.sha256,a.output,children,a.panel)
    else:
        with record_lock(a.output/"selection.lock"):
            shared.fit(p,a.sha256,a.output,children,arms=tuple(model.SETTINGS),measurement=fitting_measure,
                       schema=model.SCHEMA,replay=a.stage=="replay")
            select_checkpoint(p,a.sha256,a.output,a.stage=="replay")


if __name__=="__main__":
    main()
