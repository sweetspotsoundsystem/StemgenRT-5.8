"""Compare the four assignments of local and global memory on matched histories."""
import argparse
from collections import defaultdict
import math
from pathlib import Path

import torch

from . import checkpoint, data, recurrent_history as method, recurrent_history_data as cfg
from .peer_readout_training import allowed, read, save, sha, record_lock
from .rhythm_frozen import configure_gpu, read_song
from .rhythm_measurements import stats


def effects(row, name, target, interval):
    """Positive values mean that the earlier source increased error after the cut."""
    def take(values):
        return math.fsum(values[j] for j in interval)

    dry = take(row["energy"])
    if dry < 1.e-8:
        return None
    floor = 1.e-8 * dry
    error = {k:10. * math.log10((take(v[target]) + floor)/dry) for k, v in row["errors"].items()}
    total = error["11"]-error["00"]
    local = .5*((error["10"]-error["00"])+(error["11"]-error["01"]))
    glob = .5*((error["01"]-error["00"])+(error["11"]-error["10"]))
    if abs(total-local-glob) > 1.e-10:
        raise ArithmeticError("Broken two-state decomposition")
    change = take(row["change_from_absent"]["11"])
    return dict(total=total, local=local, global_state=glob, erase_local=error["11"]-error["01"],
                erase_global=error["11"]-error["10"], absolute_error=error["11"],
                state_change_db=10. * math.log10((change+floor)/dry))


def load_models(plan):
    models = {}
    for name in cfg.TARGETS:
        ref = plan["models"][name]
        model = checkpoint.load_model(ref["path"], expected_sha256=ref["sha256"], role="ema", device="cuda")
        if (model.training or tuple(model.sources) != (name,) or
                any(p.device.type != "cuda" or p.requires_grad for p in model.parameters())):
            raise RuntimeError("Expected frozen single-source CUDA model")
        models[name] = model
    return models


def validate(p, path, digest):
    if (sha(path) != digest or p["schema"] != cfg.SCHEMA or p["seed"] != cfg.SEED or
            p["optimizer_updates"] or p["fit_device"] is not None or p["score_device"] != "cuda"
            or p["objective"]["windows"] != list(map(list, cfg.WINDOWS)) or p["objective"]["cut"] != cfg.CUT
            or p["objective"]["common"] != cfg.COMMON or p["objective"]["quiet_gain"] != method.CONDITIONS["quiet"]):
        raise ValueError("Changed paired-history diagnostic")
    for key, h in (p["source_bindings"] | p["input_bindings"]).items():
        if sha(key) != h:
            raise ValueError("Changed study file " + key)
    allowed(p)


def identity(d, item):
    return dict(plan_sha256=d, item=item, device="cuda:0")


def require_row(row, expected):
    if any(row[k] != v for k,v in expected.items()):
        raise ValueError("Changed history identity")
    for name, records in row["results"].items():
        if name not in row["item"]["selected"]:
            raise ValueError("Unexpected source")
        for condition, record in records.items():
            if (condition not in method.CONDITIONS or record["absent_sha256"] == record["present_sha256"]
                    or not all(record[k] for k in ("exact_replay", "exact_transplant", "same_audio_history"))
                    or (condition == "stop" and any(record["source_energy"]))):
                raise ValueError("Changed history diagnostic result")


def evaluate(p, digest, out):
    configure_gpu(p)
    peers = load_models(p)
    m = p["manifest"]
    tracks = {t.track_id:t for t in data.load_manifest(
        m["path"], expected_split="train", expected_sha256=m["sha256"], verify_audio_hashes=False).tracks}
    for i, info in enumerate(p["artists"]):
        allowed(p)
        path = out/f"{i:03}.json"
        key = identity(digest, info)
        if path.exists():
            require_row(read(path), key)
            continue
        partial = path.with_suffix(".partial")
        row = read(partial) if partial.exists() else key | dict(results={})
        require_row(row, key)
        selected = info["selected"]
        offsets = sorted({v["offset"] for v in selected.values()})
        item = info["item"] | {"offsets": offsets}
        waves = dict(zip(offsets, read_song(p, tracks, item, cfg.LENGTH), strict=True))
        for name, spot in selected.items():
            material = waves[spot["offset"]]
            if cfg.active(material, name) != spot["reference_power"]:
                raise ArithmeticError("Waveform levels no longer match enrollment")
            media = {k:v.to("cuda") for k, v in material.items()}
            branch = row["results"].setdefault(name, {})
            for condition in method.CONDITIONS:
                allowed(p)
                if condition in branch:
                    continue
                branch[condition] = method.measure(peers, media, name, condition)
                require_row(row, key)
                save(partial, row)
        save(path, row)
        partial.unlink(missing_ok=True)
        print("artist", i+1, "targets", len(selected), flush=True)


def report(p, digest, out):
    collected = defaultdict(list)
    receipts = {}
    sections = {"early":(0,), "middle":(1,), "late":(2,), "primary":(0, 1), "all":(0, 1, 2)}
    for i, info in enumerate(p["artists"]):
        path = out/f"{i:03}.json"
        row = read(path)
        require_row(row, identity(digest, info))
        receipts[path.name] = sha(path)
        if set(row["results"]) != set(info["selected"]):
            raise ValueError("Missing selected experiment")
        root = info["item"]["root"]
        domain = "commercial" if "path" in info["item"] else "studio"
        for name, records in row["results"].items():
            if set(records) != set(method.CONDITIONS):
                raise ValueError("Both stops and quiet continuations are required")
            for label, ix in sections.items():
                values = {}
                for condition, record in records.items():
                    for target in (name, "other"):
                        keys = effects(record, name, target, ix)
                        if keys is not None:
                            values.update({f"{condition}_{target}_{k}":v for k,v in keys.items()})
                collected[domain, name, label].append((root, values))
    tables = {d:{s:{} for s in cfg.TARGETS} for d in ("studio", "commercial")}
    for (domain, name, label), rows in collected.items():
        keys = sorted(set().union(*(v.keys() for r, v in rows)))
        tables[domain][name][label] = {
            k:stats([v.get(k) for r, v in rows], [r for r,v in rows]) for k in keys}

    def supported(source, domain, branch):
        primary = tables[domain][source]["primary"]
        total = primary[f"stop_{source}_total"]
        state = primary[f"stop_{source}_erase_{branch}"]
        return (total["n"] >= 16 and total["mean"] is not None and total["mean"] >= .5
                and total["lower"] > 0. and state["mean"] is not None and state["mean"] >= .25
                and state["lower"] > 0.)

    leads = {s:[branch for branch in ("local", "global")
                if all(supported(s, d, branch) for d in tables)] for s in cfg.TARGETS}
    save(out/"result.json", dict(plan_sha256=digest, panels=tables, files=receipts, leads=leads,
                                 optimizer_updates=0, deployment_qualified=False))
    print("Recurrent carryover", leads, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("score","report"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = read(args.plan)
    validate(plan, args.plan, args.sha256)
    with record_lock(args.output/"history.lock"):
        (evaluate if args.stage == "score" else report)(plan, args.sha256, args.output)


if __name__ == "__main__":
    main()
