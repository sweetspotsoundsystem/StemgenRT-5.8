"""Assemble the complete live graph, including the adapted worker weights."""
import argparse
import copy
import json
from pathlib import Path

import torch

from . import band_state_remix_export as live
from . import checkpoint, recurrent_screen as core, recurrent_screen_training as train
from .peer_readout_training import read, sha


def endpoint(p,folder,h):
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
            or ep["logical_state"]!=train.seal(state) or ep["feature_sha256"]!=state["cache"]
            or [r["step"] for r in state["replays"]]!=list(train.REPLAYS) or state["replays"]!=ep["replays"]
            or [r["batch"] for r in state["history"]]!=p["order"]
            or ep["ema"]!={a:checkpoint.state_sha256(v) for a,v in state["ema"].items()}):
        raise ValueError("The final moving average and its endpoint do not match")
    return state["ema"]


def components(peers,state,arm):
    core.model.stream.verify(peers)
    if arm not in core.ARMS or tuple(state)!=core.ARMS:
        raise ValueError("Unexpected screen or candidate")
    device = next(peers["drums"].parameters()).device
    head = core.model.BandStateRemix(core.route(arm)).to(device)
    group = torch.nn.ModuleDict({"head":head})
    if arm=="joint":
        group["recurrent"] = copy.deepcopy(core.recurrent(peers))
    group.load_state_dict(state[arm],strict=True)
    group.eval().requires_grad_(False)
    for k,v in group.items():
        core.check_branch(arm if k=="head" else "recurrent",v)
    return head,group["recurrent"] if arm=="joint" else None


def load_fitted(p,folder,h,arm):
    if arm not in core.ARMS:
        raise ValueError("Unknown live model")
    state = endpoint(p,folder,h)
    peers = {k:checkpoint.load_model(p["models"][k]["path"],expected_sha256=p["models"][k]["sha256"],
                 role="ema",device="cpu") for k in core.model.SOURCES}
    core.data.verify_parents(peers)
    return core.live_model(peers,arm,*components(peers,state,arm))


def export_fp32(net,path):
    """Write a self-contained graph, including workers and inline output."""
    return live.export_fp32(net,path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan",required=True,type=Path)
    parser.add_argument("--sha256",required=True)
    parser.add_argument("--endpoint-sha256",required=True)
    parser.add_argument("--arm",choices=core.ARMS,required=True)
    parser.add_argument("--destination",required=True,type=Path)
    args = parser.parse_args()
    records = args.plan.resolve().parent/"records"
    if sha(args.plan)!=args.sha256 or sha(records/"endpoint.json")!=args.endpoint_sha256:
        raise ValueError("Mismatched training inputs or endpoint")
    model = load_fitted(read(args.plan),records,args.sha256,args.arm)
    print(json.dumps(export_fp32(model,args.destination),sort_keys=True))


if __name__=="__main__":
    main()
