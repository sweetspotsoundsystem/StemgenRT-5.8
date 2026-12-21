"""Export a reference-weighted rhythm proposal. Use agreed_rhythm.finish_hop at playback."""
import argparse
from pathlib import Path

from . import agreed_rhythm as model, agreed_rhythm_training as training, feasible_rhythm_export as core
from .peer_readout_training import read, sha

OPTIONS = model.ARMS


def graph(net,destination,metadata):
    return core.graph(net,destination,metadata,smooth=True)


def export(plan, digest, records, arm, destination):
    p = read(plan)
    training.check_plan(p, plan, digest)
    if arm not in OPTIONS:
        raise ValueError("Unknown guide arm")
    heads = training.deploy(p, digest, records, "cpu")
    info = dict(plan_sha256=digest, endpoint_sha256=sha(records/"endpoint.json"),
                checkpoint_sha256=sha(records/"current.pt"), arm=arm, targets_sha256=sha(records/"targets.json"),
                parents={k:v["sha256"] for k,v in p["models"].items()})
    return graph(heads[arm], destination, info)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--arm", choices=OPTIONS, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    print(export(args.plan, args.sha256, args.records, args.arm, args.output))
