"""Measure frozen Bass cascades on a registered catalogue of complete stereo recordings."""
import argparse
from collections import Counter
import os
from pathlib import Path

import numpy as np
import torch

from . import bass_protected_drums, conditioned_bass_confirmation, drum_conditioned_report
from . import drum_conditioned_training, fader_null, protected_drum_training, reciprocal_confirmation
from .bandwise_drum_blend import teacher_gain
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, record_lock, save, sha
from .vocal_symmetry_training import systems

SCHEMA = "recordpool-cascade-transfer-v1"


def coefficients(plan, device):
    ref = plan["protected_model"]
    prior = read(ref["plan_path"])
    if (sha(ref["plan_path"]) != ref["plan_sha256"] or prior["peers"] != plan["peers"]
            or prior["teacher"] != plan["teacher"]):
        raise ValueError("Changed upstream Bass model")
    weights = bass_protected_drums.load_weights(
        prior, ref["checkpoint_path"], ref["checkpoint_sha256"], ref["plan_sha256"], device
    )
    return teacher_gain(plan, device), {key:float(weights[key]) for key in plan["candidates"]}


def measure(peers, mix, truth, start, gain, weights, device):
    if weights:
        return protected_drum_training.measure(peers, mix, truth, start, gain, device, weights)
    return reciprocal_confirmation.measure(peers, mix, truth, start, gain, {}, device)


def score(plan, digest, directory):
    device = torch.device("cuda:0")
    peers = fader_null.peer_models(systems(plan, "cuda"))
    gain, weights = coefficients(plan, device)
    folder = directory / "songs"
    folder.mkdir(parents=True, exist_ok=True)
    for i, item in enumerate(plan["songs"]):
        allowed(plan)
        path = folder / f"{i:03}.json"
        identity = dict(plan_sha256=digest, device=str(device), item=item)
        with record_lock(path.with_suffix(".lock")):
            if path.exists():
                doc = read(path)
                if any(doc[k] != v for k, v in identity.items()):
                    raise ValueError("Saved recording belongs to a different comparison")
                continue
            audio = conditioned_bass_confirmation.original_audio(item)
            truth = {stem:audio[stem][None] for stem in fader_null.SOURCES}
            song, = measure(peers, audio["mixture"][None], truth, 0, gain, weights, device)
            guards = []
            length = plan["warmup_samples"] + plan["scored_samples"]
            for offset in item["offsets"]:
                allowed(plan)
                segment = {k:v[..., offset:offset+length] for k, v in audio.items()}
                mix, refs = drum_conditioned_training.views(segment, True)
                isolated, muted = measure(peers, mix[1:], {k:v[1:] for k, v in refs.items()},
                                          plan["warmup_samples"], gain, weights, device)
                guards.append(dict(offset=offset, solo=isolated, absent=muted))
            save(path, identity | dict(song=song, guards=guards))
            del audio, truth, segment, mix, refs
        print("scored", i+1, item["root"], item["id"], item["frames"], flush=True)


def summarize(groups, seed):
    """Bootstrap artists within each original stratum and retain their observed weights."""
    counts = {key:len(groups[key]) for key in sorted(groups)}
    means = {key:None for key in counts}
    n = sum(counts.values())
    if n == 0:
        return dict(artists=counts, by_stratum=means, mean=None, ci95=[None,None], ci975=[None,None])
    rng = np.random.default_rng(seed)
    samples = np.zeros(20000)
    total = 0.
    for key, size in counts.items():
        if size:
            values = np.asarray(groups[key], dtype=np.float64)
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite paired artist score")
            means[key] = float(values.mean())
            total += values.sum()
            indices = rng.integers(size, size=(len(samples), size))
            samples += values[indices].sum(axis=1)
    bounds = np.quantile(samples/n, [.0125, .025, .975, .9875])
    return dict(artists=counts, by_stratum=means, mean=float(total/n),
                ci95=bounds[[1,2]].tolist(), ci975=bounds[[0,3]].tolist())


def decision(table, *, protected):
    bass = table["bass"]
    def above(key, value):
        return table[key]["mean"] is not None and table[key]["mean"] >= value
    bound = bass["ci975" if protected else "ci95"][0]
    return dict(bass=above("bass", .04 if protected else .10) and bound is not None and bound > 0,
                both_strata=all(v is not None and v >= 0 for v in bass["by_stratum"].values()),
                other=above("other", -.02 if protected else 0), instruments=above("instruments", 0),
                isolated=above("solo", -.05 if protected else -.10), muted=above("absent", -.05 if protected else -.10))


def report(plan, digest, directory):
    docs, files = [], {}
    geometry = []
    for i, item in enumerate(plan["songs"]):
        path = directory / "songs" / f"{i:03}.json"
        doc = read(path)
        if (doc["plan_sha256"] != digest or doc["item"] != item or doc["device"] != "cuda:0"
                or doc["song"]["frames"] != item["frames"] or [g["offset"] for g in doc["guards"]] != item["offsets"]):
            raise ValueError("Incomplete full-song or isolated/muted evaluation")
        docs.append(doc)
        files[path.name] = sha(path)
        geometry.append(max(v["frames"] for v in item["files"].values()) - item["frames"])
    groups = Counter(d["item"]["root"] for d in docs)
    if (dict(groups) != plan["coverage"] or len(docs) != len({d["item"]["artist"] for d in docs})
            or set(groups) != {"vocal_rich", "instrumental"}):
        raise ValueError("Artist panel differs from its registered coverage")
    panels, criteria = {}, {}
    for arm in ("teacher", *plan["candidates"]):
        baseline = "parent" if arm == "teacher" else "teacher"
        rows = []
        for doc in docs:
            vals = drum_conditioned_report.per_artist(doc, arm, baseline)
            trio = [vals[k] for k in ("drums","bass","other")]
            vals["instruments"] = float(np.mean(trio)) if None not in trio else None
            rows.append((doc["item"]["root"], vals))
        table = {k:summarize({label:[v[k] for tag,v in rows if tag == label and v[k] is not None]
                              for label in groups}, plan["seed"]) for k in rows[0][1]}
        panels[f"{arm}_vs_{baseline}"] = table
        criteria[arm] = decision(table, protected=arm != "teacher")
    confirmed = {k:all(v.values()) for k,v in criteria.items()}
    frames = sum(v["song"]["frames"] for v in docs)
    save(directory/"result.json", dict(plan_sha256=digest, files=files, panels=panels, confirmed=confirmed,
         criteria=criteria, coverage=dict(groups), frames=frames, catalogue_tracks=plan["catalogue_tracks"],
         unequal_lengths=sum(v > 0 for v in geometry), max_trailing_samples=max(geometry)))
    print("Catalogue decision", confirmed, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("score", "report"))
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    p = read(args.plan)
    if sha(args.plan) != args.sha256 or p["schema"] != SCHEMA or any(
        sha(f) != h for f,h in (p["source_bindings"] | p["input_bindings"]).items()
    ):
        raise ValueError("Changed catalogue, model inputs or source")
    allowed(p)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == "report":
        report(p, args.sha256, args.output)
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES") != p["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("The registered GPU is unavailable")
    configure(p["seed"], "cuda")
    if runtime("cuda") != p["training_runtime"]:
        raise ValueError("Changed scoring runtime")
    score(p, args.sha256, args.output)


if __name__ == "__main__":
    main()
