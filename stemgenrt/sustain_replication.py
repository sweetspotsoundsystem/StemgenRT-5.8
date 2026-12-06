"""Prospective assessment of equal-energy swaps on artists outside the discovery study."""
import argparse
from pathlib import Path
import os

import numpy as np
import torch

from . import fader_null, stem_swap, stem_swap_report, sustain_match as match
from .joint_residual_training import check_track, read_audio
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, record_lock, save, sha
from .vocal_symmetry_training import systems


@torch.inference_mode()
def score(plan, digest, out):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != plan["gpu_uuid"] or torch.cuda.device_count() != 1:
        raise RuntimeError("Registered CUDA device is unavailable")
    configure(plan["seed"], "cuda")
    if runtime("cuda") != plan["training_runtime"]:
        raise RuntimeError("Incorrect GPU runtime")
    children = systems(plan, "cuda")
    peers = fader_null.peer_models(children)
    seen = set()
    warm = plan["warmup_samples"]
    for index, item in enumerate(plan["panel"]):
        allowed(plan)
        file = out / f"{index:03}.json"
        with record_lock(file.with_suffix(".lock")):
            if file.exists():
                prior = read(file)
                if prior["item"] != item or prior["plan_sha256"] != digest:
                    raise ValueError("Mismatched saved artist")
                continue
            t = children[0][item["id"]]
            check_track(t, item)
            crossings = []
            for pair in item["pairs"]:
                allowed(plan)
                clips = [read_audio(t, item["passages"][j]["offset"], plan, seen) for j in pair["indices"]]
                reproduced, masks = match.reference_pair(*clips, warm)
                if reproduced is None or dict(indices=pair["indices"], **reproduced) != pair:
                    raise ValueError("Reference-only matching changed")
                for reverse in (False, True):
                    anchor, other = clips[::-1] if reverse else clips
                    waves, ref, gain = match.balanced_crossing(anchor, other, pair, warm)
                    waves = waves.to("cuda"); ref = ref.to("cuda")
                    pred = fader_null.render(peers, waves, warm)
                    energy, controls = stem_swap.statistics(pred, waves, ref, warm, masks)
                    observed = match.measured_gap(energy)
                    if abs(observed) > plan["max_actual_gap_db"]:
                        raise ArithmeticError("Interventions have different realized sustain energy")
                    crossings.append(dict(indices=pair["indices"], reverse=reverse, common_gain=gain,
                                          realized_gap_db=observed, energy=energy, controls=controls))
            save(file, dict(plan_sha256=digest, item=item, device=str(next(peers.parameters()).device), crossings=crossings))
        print(index+1, item["artist"], len(crossings), flush=True)


def estimate(rows, seed):
    samples = []
    for row in rows:
        a = stem_swap_report.artist_scores(row["crossings"], match.CONDITION) if row["crossings"] else None
        if a is not None:
            first = a["drums_into_bass"]["leak_db"]; second = a["bass_into_drums"]["leak_db"]
            samples.append([first, second, first-second])
    if not samples:
        return dict(artists=0, positive=0, means=None, ci95=None)
    val = np.asarray(samples)
    rng = np.random.default_rng(seed)
    draw = rng.integers(len(val), size=(20000, len(val)))
    return dict(artists=len(val), positive=int((val[:, 2]>0).sum()), means=val.mean(axis=0).tolist(),
                ci95=np.quantile(val[draw].mean(axis=1), [.025, .975], axis=0).T.tolist())


def report(plan, digest, out):
    rows = []; files = {}
    for i, item in enumerate(plan["panel"]):
        f = out / f"{i:03}.json"; row = read(f)
        if (row["item"] != item or row["plan_sha256"] != digest or row["device"] != "cuda:0" or
                len(row["crossings"]) != 2*len(item["pairs"])):
            raise ValueError("Missing or mismatched registered evidence")
        rows.append(row); files[f.name] = sha(f)
    primary = estimate([r for r in rows if r["item"]["root"] == plan["primary_corpus"]], plan["seed"])
    other = {k: estimate([r for r in rows if r["item"]["root"] == k], plan["seed"])
             for k in sorted({r["item"]["root"] for r in rows} - {plan["primary_corpus"]})}
    pooled = estimate(rows, plan["seed"])
    qualifies = bool(primary["artists"] >= plan["min_primary_artists"] and
                     primary["ci95"][2][0] > 0 and primary["positive"] > primary["artists"]/2)
    q = [x for r in rows for x in r["crossings"]]
    result = dict(plan_sha256=digest, files=files, primary=primary, descriptive_corpora=other,
                  all_artists=pooled, enrolled=len(rows), quartets=len(q), qualifies=qualifies,
                  max_gap_db=max((abs(x["realized_gap_db"]) for x in q), default=None),
                  control_max=max((v for x in q for v in x["controls"].values()), default=None), optimizer_updates=0)
    save(out/"result.json", result)
    print("Replicates:", qualifies, primary, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("score", "report"))
    cli.add_argument("--plan", required=True, type=Path)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    plan = read(args.plan)
    if sha(args.plan) != args.sha256 or plan["schema"] != "matched-sustain-replication-v1":
        raise ValueError("Protocol mismatch")
    if any(sha(f) != h for f,h in (plan["source_bindings"] | plan["input_bindings"]).items()):
        raise ValueError("Changed reference or source")
    allowed(plan); args.output.mkdir(exist_ok=True, parents=True)
    (score if args.stage == "score" else report)(plan, args.sha256, args.output)


if __name__ == "__main__":
    main()
