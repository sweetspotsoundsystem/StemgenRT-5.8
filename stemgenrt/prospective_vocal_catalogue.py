"""Evaluate the fixed serial shrinkage model on previously unused commercial vocal artists."""
import argparse
import os
from pathlib import Path

import torch

from . import shrinkage_catalogues as catalog
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, save, sha

SCHEMA = "prospective-vocal-catalogue-v1"
PANEL = "prospective"


def report(p, digest, out):
    arms = ("constant", catalog.model.FULL, catalog.model.FROZEN)
    pairs = [(a,b) for a in arms for b in ("parent","teacher")]
    pairs.extend([("constant",catalog.model.FULL),("constant",catalog.model.FROZEN),("teacher","parent")])
    panels, coverage, files, tails = catalog.summarize(p, digest, out, arms, pairs, labels=(PANEL,))
    tab = panels[PANEL]["constant_vs_teacher"]
    fixed = panels[PANEL]["constant_vs_" + catalog.model.FROZEN]
    checks = catalog.criteria(tab, fixed)
    checks["eligible_vocal_artists"] = sum(tab["vocals"]["artists"].values()) >= 48
    save(out/"result.json", dict(plan_sha256=digest, panels=panels, coverage=coverage, files=files, vocal_tails=tails,
         criteria=checks, qualifies=all(checks.values()), selection_sha256=p["prospective_panel"]["sha256"]))
    print("Prospective artist test",coverage[PANEL]["artists"],checks,flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("score","report"))
    cli.add_argument("--plan",required=True,type=Path)
    cli.add_argument("--sha256",required=True)
    cli.add_argument("--output",required=True,type=Path)
    a = cli.parse_args()
    p = read(a.plan)
    if (sha(a.plan) != a.sha256 or p["schema"] != SCHEMA or p["score_device"] != "cuda" or p["optimizer_updates"] != 0
            or p["candidates"] != ["constant"] or list(p["assessments"]) != [PANEL]
            or any(sha(f) != h for f,h in (p["input_bindings"] | p["source_bindings"]).items())):
        raise ValueError("Changed prospective catalogue or model")
    selection = p["prospective_panel"]
    if sha(selection["path"]) != selection["sha256"] or p["assessments"][PANEL]["songs"] != read(selection["path"])["songs"]:
        raise ValueError("Changed prospective artist addresses")
    allowed(p)
    a.output.mkdir(exist_ok=True,parents=True)
    if a.stage == "report":
        report(p,a.sha256,a.output)
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES") != p["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("The registered assessment GPU is unavailable")
    configure(p["seed"],"cuda")
    if runtime("cuda") != p["training_runtime"]:
        raise ValueError("Changed registered assessment runtime")
    catalog.score(p,a.sha256,a.output,PANEL)


if __name__ == "__main__":
    main()
