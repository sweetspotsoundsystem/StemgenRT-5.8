"""Run a prospective, label-matched intervention on independent recorded multitracks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path

import torch

from . import fader_null, stem_swap, studio_sustain_audio as audio, sustain_match as match
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, record_lock, save, sha
from .sustain_replication import estimate
from .vocal_symmetry_training import systems


def prepare_all(plan, digest, out):
    memory = {}
    def prepare_one(job):
        i, item = job; allowed(plan)
        receipt, fresh = audio.prepare(plan, item)
        receipt["plan_sha256"] = digest
        dest = out/"references"/f"{i:03}.json"
        if dest.exists():
            if read(dest) != receipt:
                raise ValueError("Source measurements differ from a completed reference pass")
        else:
            save(dest, receipt)
        return i, receipt, fresh
    refdir = out/"references"; refdir.mkdir(exist_ok=True)
    index = {}
    with ThreadPoolExecutor(max_workers=plan["download_workers"]) as pool:
        for i, rec, fresh in pool.map(prepare_one, enumerate(plan["panel"])):
            memory[i] = rec, fresh
            index[f"{i:03}.json"] = sha(refdir/f"{i:03}.json")
            print("reference", i+1, rec["artist"], len(rec["pairs"]), flush=True)
    gate = dict(plan_sha256=digest, files=index)
    f = out/"reference-index.json"
    if f.exists() and read(f) != gate:
        raise ValueError("The registered reference panel changed")
    save(f, gate)
    return memory


@torch.inference_mode()
def score(plan, digest, out):
    if torch.cuda.device_count() != 1 or os.environ.get("CUDA_VISIBLE_DEVICES") != plan["gpu_uuid"]:
        raise RuntimeError("Registered GPU unavailable for the studio assessment")
    configure(plan["seed"], "cuda")
    if runtime("cuda") != plan["training_runtime"]:
        raise ValueError("Changed inference runtime")
    memory = prepare_all(plan, digest, out)
    # Both the cohort and all level-matching decisions are durable before the model is loaded.
    allowed(plan); net = fader_null.peer_models(systems(plan, "cuda")); warm = plan["warmup_samples"]
    for i, item in enumerate(plan["panel"]):
        allowed(plan)
        rec, clips = memory.pop(i); path = out/f"{i:03}.json"
        with record_lock(path.with_suffix(".lock")):
            ident = dict(plan_sha256=digest, artist=item["artist"], song=item["song"],
                         reference_sha256=sha(out/"references"/path.name), device=str(next(net.parameters()).device))
            if path.exists():
                if any(read(path)[k] != v for k,v in ident.items()):
                    raise ValueError("Different studio recording or plan in saved score")
                continue
            crossings = []
            for pair in rec["pairs"]:
                a, b = (clips[j] for j in pair["indices"])
                ref, masks = match.reference_pair(a, b, warm)
                if dict(indices=pair["indices"], **ref) != pair:
                    raise ValueError("Changed pre-inference sustain region")
                for rev in (False, True):
                    allowed(plan)
                    first, second = (b,a) if rev else (a,b)
                    waves, targets, gain = match.balanced_crossing(first, second, pair, warm)
                    waves = waves.cuda(); targets = targets.cuda()
                    pred = fader_null.render(net, waves, warm)
                    energy, controls = stem_swap.statistics(pred, waves, targets, warm, masks)
                    gap = match.measured_gap(energy)
                    if abs(gap) > plan["max_actual_gap_db"]:
                        raise ArithmeticError("Realized intervention mismatch")
                    crossings.append(dict(indices=pair["indices"], reverse=rev, common_gain=gain,
                                          realized_gap_db=gap, energy=energy, controls=controls))
            save(path, ident | dict(crossings=crossings))
        print("score", i+1, item["artist"], len(crossings), flush=True)


def report(plan, digest, out):
    rows, files = [], {}
    refs = read(out/"reference-index.json")
    if refs["plan_sha256"] != digest:
        raise ValueError("Invalid reference panel")
    for i, item in enumerate(plan["panel"]):
        f = out/f"{i:03}.json"; ref = out/"references"/f.name
        row = read(f); pre = read(ref)
        if (row["plan_sha256"] != digest or row["artist"] != item["artist"] or row["song"] != item["song"] or
                row["device"] != "cuda:0" or sha(ref) != refs["files"][f.name] or row["reference_sha256"] != sha(ref) or
                len(row["crossings"]) != 2*len(pre["pairs"])):
            raise ValueError("Incomplete studio artist record")
        rows.append(row); files[f.name] = sha(f)
    metric = estimate(rows, plan["seed"])
    threshold = plan["min_primary_artists"]
    qualifies = bool(metric["artists"] >= threshold and metric["ci95"][2][0] > 0 and
                     metric["positive"] > metric["artists"]/2)
    crossings = [q for r in rows for q in r["crossings"]]
    result = dict(plan_sha256=digest, files=files, references_sha256=sha(out/"reference-index.json"),
                  enrolled=len(rows), quartets=len(crossings), primary=metric, qualifies=qualifies, optimizer_updates=0,
                  max_gap_db=max((abs(q["realized_gap_db"]) for q in crossings), default=None),
                  control_max=max((v for q in crossings for v in q["controls"].values()), default=None))
    save(out/"result.json", result)
    print(json.dumps({"replicates": qualifies, "primary": metric}), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("score","report"))
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args(); plan = read(args.plan)
    if sha(args.plan) != args.sha256 or plan["schema"] != "independent-studio-sustain-v1":
        raise ValueError("Wrong studio protocol")
    import requests
    import scipy
    import soundfile
    if {"scipy": scipy.__version__, "soundfile": soundfile.__version__, "requests": requests.__version__} != plan["audio_runtime"]:
        raise ValueError("Changed audio or transport runtime")
    if any(sha(f) != h for f,h in (plan["source_bindings"] | plan["input_bindings"]).items()):
        raise ValueError("Changed study source or input")
    allowed(plan); args.output.mkdir(parents=True, exist_ok=True)
    (score if args.stage == "score" else report)(plan, args.sha256, args.output)


if __name__ == "__main__":
    main()
