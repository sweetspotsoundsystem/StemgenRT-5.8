"""Compare causal and offline offset combinations using one natural clip per fitting artist."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from . import data, phase_carrier as dsp, phase_carrier_data as cfg
from .peer_readout_training import allowed, read, record_lock, save, sha
from .recurrent_history import hash_audio
from .recurrent_history_evaluation import load_models
from .rhythm_frozen import configure_gpu, read_song
from .rhythm_measurements import stats


def validate(p, path, digest):
    objective = p["objective"]
    if (sha(path) != digest or p["schema"] != cfg.SCHEMA or p["seed"] != cfg.SEED
            or p["score_device"] != "cuda" or p["fit_device"] is not None or p["optimizer_updates"]
            or objective["live"] != list(dsp.LIVE) or objective["offline"] != list(dsp.OFFLINE)
            or objective["offsets"] != list(dsp.OFFSETS) or objective["taper"] != dsp.FADE
            or objective["start"] != cfg.START or objective["end"] != cfg.END or objective["frames"] != cfg.LENGTH):
        raise ValueError("Changed offset experiment")
    allowed(p)
    for f,h in (p["source_bindings"] | p["input_bindings"]).items():
        if sha(f) != h:
            raise ValueError(f"Changed study file {f}")


def check(row, song, digest, path):
    if (row["item"] != song or row["plan_sha256"] != digest or row["device"] != "cuda:0"
            or row["curves_sha256"] != sha(path) or row["errors"]["base"] != row["errors"]["duplicate"]
            or not row["exact_residual"] or any(row["perturbation"][k] != 0 for k in dsp.LIVE)
            or row["perturbation"]["full"] == 0 or row["perturbation"]["late"] == 0):
        raise ValueError("Mismatched offset row")


@torch.no_grad()
def evaluate(p, digest, out):
    configure_gpu(p)
    peers = load_models(p)
    ref = p["manifest"]
    library = data.load_manifest(ref["path"], expected_split="train", expected_sha256=ref["sha256"],
                                 verify_audio_hashes=False)
    tracks = {t.track_id:t for t in library.tracks}
    for index, song in enumerate(p["artists"]):
        allowed(p)
        path = out/f"{index:03}.json"
        curves = path.with_suffix(".npz")
        if path.exists():
            check(read(path), song, digest, curves)
            continue
        sample, = read_song(p, tracks, song, cfg.LENGTH)
        mix = sample["mixture"][None].cuda()
        target = torch.stack([sample[k] for k in dsp.ROLES]).cuda()
        wave, bounds = dsp.render(peers, mix)
        allowed(p)
        # Straddle several block positions. No perturbation is used for a quality score.
        point = cfg.START + (238 + index*13 % 1024)*dsp.HOP
        changed = dsp.verify_deadline(peers, mix, wave, point)
        summary, profile = cfg.score(mix, target, wave)
        save(curves, profile, binary=True)
        row = dict(plan_sha256=digest, device=str(mix.device), item=song, dry_sha256=hash_audio(mix),
                   curves_sha256=sha(curves), exact_residual=True, max_absolute=bounds,
                   unchanged_input=point, perturbation=changed, **summary)
        check(row, song, digest, curves)
        save(path, row)
        del wave, target, mix
        print("artist", index+1, flush=True)


def paired(rows):
    groups = [x["item"]["root"] for x in rows]
    table, deltas = {}, {}
    for arm in dsp.ARMS[1:]:
        cases = [cfg.gains(x, arm) for x in rows]
        table[arm] = {k:stats([c[k] for c in cases], groups) for k in cases[0]}
        deltas[arm] = [c["four_stems"] for c in cases]

    def difference(a,b,scale):
        return stats([x-scale*y if x is not None and y is not None else None
                      for x,y in zip(deltas[a],deltas[b],strict=True)], groups)

    controls = {a+"_vs_"+b:difference(a,b,1.) for a,b in cfg.PAIRS}
    controls.update({a+"_vs_half_full":difference(a,"full",.5) for a in dsp.CHEAP})
    return dict(scores=table, differences=controls, artist_deltas=deltas)


def qualifies(table, arm):
    full = table["scores"]["full"]["four_stems"]
    a = table["scores"][arm]["four_stems"]
    margin = table["differences"][arm+"_vs_half_full"]
    return (full["n"] >= 16 and full["mean"] is not None and full["lower"] > 0
            and a["lower"] > 0 and margin["mean"] >= 0
            and all(table["scores"][arm][s]["mean"] >= 0 for s in dsp.ROLES))


def report(p, digest, out):
    all_rows, profiles = defaultdict(list), {}
    files = {}
    for i, song in enumerate(p["artists"]):
        path = out/f"{i:03}.json"
        curves = path.with_suffix(".npz")
        row = read(path)
        check(row, song, digest, curves)
        domain = "commercial" if "path" in song else "studio"
        files[path.name] = sha(path)
        all_rows[domain].append(row)
        with np.load(curves, allow_pickle=False) as bundle:
            for key in ("count","error"):
                name = domain + "_" + key
                if name not in profiles:
                    profiles[name] = np.zeros_like(bundle[key])
                profiles[name] += bundle[key]
    tables = {k:paired(v) for k,v in all_rows.items()}
    if set(tables) != {"studio","commercial"}:
        raise ValueError("Both panels are required")
    leads = [k for k in dsp.CHEAP if all(qualifies(t,k) for t in tables.values())]
    pooled = out/"phase.npz"
    save(pooled, profiles, binary=True)
    save(out/"result.json", dict(plan_sha256=digest, files=files, curves_sha256=sha(pooled),
                                 panels=tables, origins=cfg.ORIGINS, labels=cfg.LABELS, leads=leads,
                                 optimizer_updates=0, deployment_qualified=False))
    print("Offset leads", leads, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("score","report"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = read(args.plan)
    validate(plan, args.plan, args.sha256)
    with record_lock(args.output/"offset.lock"):
        (evaluate if args.stage=="score" else report)(plan, args.sha256, args.output)


if __name__=="__main__":
    main()
