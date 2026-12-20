"""Matched fixed-scale and reference-weighted supervision on identical physical inputs."""
import argparse
from pathlib import Path

from . import agreed_rhythm as selectors, agreed_rhythm_training as training, smooth_rhythm
from . import feasible_rhythm_evaluation as trial, rhythm_measurements as score
from .peer_readout_training import read, record_lock, save, sha

STUDY = trial.Study(selectors.ARMS, smooth_rhythm.protect, training.deploy, 102)
TESTS = ("safe_shared","safe_split")
CONTROLS = ("safe_joint","safe_twice")


def decision(tables, paired):
    ordinary, guards, retained = trial.decision(tables, study=STUDY)
    leads = {}
    for arm in TESTS:
        leads[arm] = retained[arm] and all(
            all(t[arm][k]["mean"] is not None and t[arm][k]["mean"] >= limit
                for k,limit in (("bass_high",-.10), ("bass_interior",-.10), ("bass_low",0.)))
            and all(paired[d][arm][k]["n"] >= 16 and paired[d][arm][k]["lower"] is not None
                    and paired[d][arm][k]["lower"] > 0 for k in CONTROLS)
            for d,t in tables.items())
    return ordinary, guards, retained, leads


def report(p,digest,out):
    tables, files, panels = trial.collect(p,digest,out,study=STUDY)
    comparisons = {
        domain:{arm:{control:score.compare(rows,arm,control)["four_stems"] for control in CONTROLS}
                for arm in TESTS}
        for domain,rows in panels.items()
    }
    ordinary, guards, retained, leads = decision(tables,comparisons)
    total = len(files)*len(STUDY.protected)*len(score.KINDS)*trial.CERTIFICATES
    save(out/"result.json",dict(plan_sha256=digest, endpoint_sha256=sha(out/"endpoint.json"),
         targets_sha256=sha(out/"targets.json"), panels=tables, paired=comparisons, files=files,
         ordinary_screen=ordinary, guards=guards, retained=retained, leads=leads,
         primary="safe_"+selectors.PRIMARY, certificates=total,
         optimizer_updates=p["optimizer_updates"], analytic_fits=p["analytic_fits"],
         deployment_qualified=False))
    print("Reference supervision screens", leads, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("train","score","report"))
    cli.add_argument("--plan",type=Path,required=True)
    cli.add_argument("--sha256",required=True)
    cli.add_argument("--output",type=Path,required=True)
    args = cli.parse_args()
    p = read(args.plan)
    training.check_plan(p,args.plan,args.sha256)
    with record_lock(args.output/"student.lock"):
        if args.stage == "score":
            trial.evaluate(p,args.sha256,args.output,study=STUDY)
        else:
            {"train":training.train,"report":report}[args.stage](p,args.sha256,args.output)


if __name__ == "__main__":
    main()
