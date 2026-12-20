"""Verify the matched assignment experiment, then export one complete streaming separator."""
import argparse
import json
from pathlib import Path

import torch

from . import checkpoint, recurrent_screen as core, stem_response as paired
from . import stem_assignment_training as train
from .peer_readout_training import read,sha


def endpoint(p,folder,h, *, train=train, reference="blend_source"):
    train.settings(p)
    if folder.name!="records" or sha(folder.parent/"experiment-plan.json")!=h:
        raise ValueError("Incorrect training plan or checkpoint directory")
    if read(folder.parent/"experiment-plan.json")!=p:
        raise ValueError("The plan in memory differs from the recorded one")
    ep = read(folder/"endpoint.json")
    state = train.checked(folder/"recovery.pt",ep["recovery_sha256"],h)
    if (ep["plan_sha256"]!=h or state["step"]!=train.TOTAL
            or ep["optimizer_updates"]!=p["optimizer_updates"] or ep["repeated_updates"]!=p["repeated_updates"]
            or ep["parents"]!=core.data.RELEASE or ep["device"]!="cuda:0" or ep["gpu_uuid"]!=p["gpu_uuid"]
            or ep["trajectory"]!=[sha(folder/f"trajectory-{s}.json") for s in train.monitor.MARKS]
            or ep["feature_sha256"]!=train.data.inventory(p,h,folder,train.TOTAL)
            or ep["logical_state"]!=train.seal(state) or ep["feature_sha256"]!=state["cache"]
            or [r["step"] for r in state["replays"]]!=list(train.REPLAYS) or state["replays"]!=ep["replays"]
            or [r["batch"] for r in state["history"]]!=p["order"]
            or any(r["after"]!=r["repeat"] for r in state["replays"])
            or ep["ema"]!={a:checkpoint.state_sha256(v) for a,v in state["ema"].items()}):
        raise ValueError("The final moving average and its endpoint do not match")
    if train.monitor.verify(p,h,folder,train.TOTAL,ep["logical_state"],methods=train.PREVIEW)!=ep["trajectory"]:
        raise ValueError("Unexpected candidate previews")
    for page in range(train.TRAINING["pages"]):
        train.match_page(p,h,folder,page)
    earlier = train.control_history(p)
    for row,control in zip(state["history"],earlier,strict=True):
        train.match_step(row,control)
    before = read(Path(p[reference]["path"]).parent/"records/endpoint.json")
    if (not any(row["values"][train.ARMS[0]][-1]>0. for row in state["history"])
            or ep["ema"][train.ARMS[0]]==before["ema"][train.BASE]):
        raise ArithmeticError("The new objective did not produce a distinct model")
    return state["ema"]


def build(peers,start,states,arm, *, train=train):
    if arm not in train.ARMS or tuple(states)!=train.ARMS:
        raise ValueError("Unknown candidate or incorrect endpoint order")
    group = paired.private(peers,start)
    group.load_state_dict(states[arm],strict=True)
    return paired.assemble(group.requires_grad_(False).eval())


def load_fitted(p,folder,h,arm, *, train=train, reference="blend_source"):
    if arm not in train.ARMS:
        raise ValueError("Unknown comparison method")
    states = endpoint(p,folder,h,train=train,reference=reference)
    peers = {k:checkpoint.load_model(p["models"][k]["path"],expected_sha256=p["models"][k]["sha256"],
                 role="ema",device="cpu") for k in core.model.SOURCES}
    core.data.verify_parents(peers)
    return build(peers,core.seed_head(p,"start","cpu"),states,arm,train=train)


def export_fp32(net,path):
    """Include the modified workers, output correction and final sample together."""
    from .band_state_remix_export import export_fp32 as write
    return write(net,path)


def export_candidate(trial, load, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--plan",required=True,type=Path)
    parser.add_argument("--sha256",required=True)
    parser.add_argument("--endpoint-sha256",required=True)
    parser.add_argument("--arm",choices=trial.ARMS,required=True)
    parser.add_argument("--destination",required=True,type=Path)
    parser.add_argument("--native",action="store_true",help="Export the full C++ worker and correction bundle")
    args = parser.parse_args()
    records = args.plan.resolve().parent/"records"
    if sha(args.plan)!=args.sha256 or sha(records/"endpoint.json")!=args.endpoint_sha256:
        raise ValueError("Mismatched training inputs or endpoint")
    model = load(read(args.plan),records,args.sha256,args.arm)
    if args.native:
        from .fused_specialists import export_bundle
        info = export_bundle(model,args.destination)
    else:
        info = export_fp32(model,args.destination)
    print(json.dumps(info,sort_keys=True))


def main():
    export_candidate(train,load_fitted,__doc__)


if __name__=="__main__":
    main()
