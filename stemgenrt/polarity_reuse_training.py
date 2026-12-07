"""Train and assess polarity reuse at the established four specialist calls per hop."""
import argparse
import os
from pathlib import Path

import torch

from . import drum_conditioned_training as shared, fader_null, polarity_reused_bass as model
from . import reciprocal_training as reciprocal
from .bandwise_drum_blend import teacher_gain
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, save, sha
from .vocal_symmetry_training import systems


def fitting_measure(peers, mix, refs, device, start):
    return shared.score_directions(model.signals(peers, mix, device, model.ARMS), mix, refs, device, start)


def assess(p, digest, out, children, label):
    peers = fader_null.peer_models(children)
    device = next(peers.parameters()).device
    end = read(out / "endpoint.json")
    weights = model.load_weights(p, out / "calibration.pt", end["checkpoint_sha256"], digest, device)
    weights["teacher"] = torch.tensor(teacher_gain(p, device), dtype=torch.float64, device=device)
    def evaluate(mix, refs, start):
        b, d, v, dirs = model.signals(peers, mix, device, model.ARMS)
        signals = (b, d, v, dirs | {"teacher":dirs["refit"]})
        return shared.score_directions(signals, mix, refs, device, start, weights)
    reciprocal.score_panel(p, digest, out, children, label, device, evaluate)


def report(p, digest, out):
    ep = out / "endpoint.json"
    end = read(ep)
    if end["plan_sha256"] != digest or end["checkpoint_sha256"] != sha(out / "calibration.pt"):
        raise ValueError("Changed reused-Bass calibration")
    candidates = model.ARMS[1:]
    comparisons = [(arm, base) for arm in model.ARMS for base in ("parent", "teacher")]
    comparisons.extend([(arm, "refit") for arm in candidates] + [("flipped_reuse", "ordinary_reuse"), ("teacher", "parent")])
    panels, intervals, files, coverage = {}, {}, {}, {}
    for label in ("development", "transfer"):
        docs = []
        for i,item in enumerate(p[label]):
            f = out / label / f"{i:03}.json"
            row = read(f)
            if row["item"] != item or row["plan_sha256"] != digest or row["endpoint_sha256"] != sha(ep) or row["device"] != "cuda:0":
                raise ValueError("Incomplete paired polarity-reuse assessment")
            docs.append(row)
            files[label + "/" + f.name] = sha(f)
        panels[label] = {a + "_vs_" + b: reciprocal.summarize(docs,a,b,p["seed"]) for a,b in comparisons}
        intervals[label] = {a:reciprocal.adjusted_artist_interval(docs, a, "teacher", "solo", p["seed"], len(candidates)) for a in candidates}
        coverage[label] = dict(songs=len(docs), frames=sum(v["song"]["frames"] for v in docs))
    def ge(tab,k,val):
        return tab[k]["mean"] is not None and tab[k]["mean"] >= val
    criteria = {}
    for arm in candidates:
        tab = panels["transfer"][arm + "_vs_teacher"]
        solo_lower = intervals["transfer"][arm][0]
        bass_lower = tab["bass"]["ci975"][0]
        criteria[arm] = dict(solo=ge(tab,"solo",.50) and solo_lower is not None and solo_lower>0,
            absent=ge(tab,"absent",.10), bass=ge(tab,"bass",-.015) and bass_lower is not None and bass_lower>=-.03,
            other=ge(tab,"other",-.03), four=ge(tab,"four_stems",-.015), original=ge(panels["transfer"][arm+"_vs_parent"],"bass",.10),
            development=ge(panels["development"][arm+"_vs_teacher"],"bass",-.025))
    passed = {k:all(v.values()) for k,v in criteria.items()}
    save(out / "result.json",dict(plan_sha256=digest,endpoint_sha256=sha(ep),fit_device=end["device"],files=files,panels=panels,
            coverage=coverage,solo_intervals=intervals,criteria=criteria,qualified_arms=passed,qualifies=any(passed.values())))
    print("Polarity reuse decisions",passed,flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("fit","replay","score","report","export"))
    cli.add_argument("--plan",type=Path,required=True)
    cli.add_argument("--sha256",required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--panel",choices=("development","transfer"))
    cli.add_argument("--arm",choices=model.ARMS)
    cli.add_argument("--onnx",type=Path)
    a=cli.parse_args()
    p=read(a.plan)
    if (sha(a.plan)!=a.sha256 or p["schema"]!=model.SCHEMA or p["fit_device"]!="cuda" or tuple(p["objective"]["arms"])!=model.ARMS
            or (a.stage=="score")!=(a.panel is not None) or (a.stage=="export")!=(a.arm is not None)
            or (a.stage=="export")!=(a.onnx is not None) or any(sha(f)!=h for f,h in (p["source_bindings"]|p["input_bindings"]).items())):
        raise ValueError("Changed polarity-reuse plan, inputs or stage")
    allowed(p)
    a.output.mkdir(exist_ok=True, parents=True)
    if a.stage=="report":
        report(p,a.sha256,a.output)
        return
    if a.stage=="export":
        from .conditioned_streaming_export import export_fp32
        ep=read(a.output/"endpoint.json")
        weights=model.load_weights(p,a.output/"calibration.pt",ep["checkpoint_sha256"],a.sha256,"cpu")
        peers=fader_null.peer_models(systems(p,"cpu"))
        export_fp32(peers,a.arm,float(weights[a.arm]),a.onnx,dict(plan_sha256=a.sha256,checkpoint_sha256=ep["checkpoint_sha256"]))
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
        shared.fit(p,a.sha256,a.output,children,arms=model.ARMS,measurement=fitting_measure,
                   schema=model.SCHEMA,replay=a.stage=="replay")


if __name__=="__main__":
    main()
