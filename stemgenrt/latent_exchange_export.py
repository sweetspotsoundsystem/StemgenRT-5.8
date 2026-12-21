"""Reconstruct all adapted parameter groups, then export the single-input graph."""
import argparse
import json
from pathlib import Path

import torch

from . import checkpoint, recurrent_screen as core, latent_exchange as task
from . import latent_exchange_training as train
from .peer_readout_training import read,sha
from .latent_exchange_workers import export_fp32,export_workers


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
            or any(r["after"]!=r["repeat"] for r in state["replays"])
            or ep["ema"]!={a:checkpoint.state_sha256(v) for a,v in state["ema"].items()}):
        raise ValueError("The final moving average and its endpoint do not match")
    return state["ema"]


def build(peers,start,states,arm):
    if arm not in task.ARMS or tuple(states)!=task.ARMS:
        raise ValueError("Unknown candidate or incorrect endpoint order")
    group = task.private(peers,start,arm)
    group.load_state_dict(states[arm],strict=True)
    return task.assemble(group.requires_grad_(False).eval(),arm)


def load_fitted(p,folder,h,arm):
    if arm not in task.ARMS:
        raise ValueError("Unknown recurrent exchange")
    states = endpoint(p,folder,h)
    peers = {k:checkpoint.load_model(p["models"][k]["path"],expected_sha256=p["models"][k]["sha256"],
                 role="ema",device="cpu") for k in core.model.SOURCES}
    core.data.verify_parents(peers)
    return build(peers,core.seed_head(p,"start","cpu"),states,arm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan",required=True,type=Path)
    parser.add_argument("--sha256",required=True)
    parser.add_argument("--endpoint-sha256",required=True)
    parser.add_argument("--arm",choices=task.ARMS,required=True)
    parser.add_argument("--destination",required=True,type=Path)
    parser.add_argument("--workers",action="store_true",help="Write concurrent workers to a new directory")
    args = parser.parse_args()
    records = args.plan.resolve().parent/"records"
    if sha(args.plan)!=args.sha256 or sha(records/"endpoint.json")!=args.endpoint_sha256:
        raise ValueError("Mismatched training inputs or endpoint")
    model = load_fitted(read(args.plan),records,args.sha256,args.arm)
    write = export_workers if args.workers else export_fp32
    print(json.dumps(write(model,args.destination),sort_keys=True))


if __name__=="__main__":
    main()
