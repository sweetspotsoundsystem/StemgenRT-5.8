"""Replay the four frozen outputs, then compare three controls with fixed Drums."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from . import fixed_drums_metrics as scores
from . import fixed_drums_protection as method
from . import inward_protection_evaluation as prior
from . import reverse_context_fusion_training as direction
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, record_lock, save, sha
from .perpendicular_bass_training import require_cuda
from .reverse_context_fusion_playback import load_weights


def bound(item):
    if sha(item["path"]) != item["sha256"]:
        raise ValueError("Playback reference changed")
    return read(item["path"])


def validate(p, path, digest):
    if (p != read(path) or digest != sha(path) or p["schema"] != scores.SCHEMA
            or p["objective"] != scores.RULE or p["seed"] != scores.SEED
            or p["fit_device"] is not None or p["score_device"] != "cuda"
            or any(type(p[k]) is not int or p[k] != 0 for k in ("analytic_fits", "optimizer_updates"))):
        raise ValueError("Invalid fixed-Drums plan")
    allowed(p)
    parent = bound(p["comparison_plan"])
    keys = ("manifest", "valid", "models", "peers", "teacher_gain", "target_source", "reverse_endpoint",
            "commercial_training", "inward_addresses", "gpu_uuid", "training_runtime", "continued_source",
            "initial_state_sha256", "refine_vocal_roundoff", "vocal_stream_block_samples", "native_graph")
    if (parent["schema"] != prior.SCHEMA or any(p[k] != parent[k] for k in keys)
            or not set(parent["stop_files"]) <= set(p["stop_files"]) or p["refine_vocal_roundoff"] is not True
            or p["vocal_stream_block_samples"] != 32768 or prior.STOP - prior.START != scores.RULE["frames"]
            or tuple(prior.KINDS) != scores.KINDS or tuple(prior.ROLES) != scores.ROLES):
        raise ValueError("Mismatch against the original playback study")
    address = bound(p["inward_addresses"])
    held = address["held"]
    artists = [v for items in held.values() for v in items]
    if (p["held"] != held or {g:len(rows) for g, rows in held.items()} != scores.GROUPS
            or len({r["artist"] for r in artists}) != 104
            or any(len(r["offsets"]) != 2 or len(set(r["offsets"])) != 2 for r in artists)):
        raise ValueError("Missing or changed development artists")
    for file, checksum in (p["input_bindings"] | p["source_bindings"]).items():
        if sha(file) != checksum:
            raise ValueError("Input or source changed")


def historical(p):
    previous = bound(p["comparison_results"])
    decision = bound(p["comparison_proof"])
    model = p["reverse_endpoint"]["sha256"]
    if (decision["plan_sha256"] != p["comparison_plan"]["sha256"]
            or decision["result_sha256"] != p["comparison_results"]["sha256"]
            or previous["plan_sha256"] != decision["plan_sha256"] or previous["endpoint_sha256"] != model
            or not previous["qualifies"] or not decision["permit_full_songs"]
            or previous["optimizer_updates"] or previous["new_fits"] or len(previous["files"]) != 104):
        raise ValueError("Unknown fixed-Drums control")
    root = Path(p["comparison_results"]["path"]).parent
    records = {}
    for group, items in p["held"].items():
        for i, item in enumerate(items):
            name = f"{group}/{i:03}.json"
            path = root/name
            if sha(path) != previous["files"][name] or p["input_bindings"].get(str(path)) != previous["files"][name]:
                raise ValueError("Changed historical input")
            old = read(path)
            if (old["item"] != item or old["plan_sha256"] != decision["plan_sha256"]
                    or old["endpoint_sha256"] != model or old["score_device"] != "cuda:0"
                    or [c["offset"] for c in old["cuts"]] != item["offsets"]
                    or any(set(c["views"]) != set(scores.KINDS) for c in old["cuts"])):
                raise ValueError("Wrong historical clip")
            records[name] = old["cuts"]
    return records


def _block_change(before, after):
    return (before != after).reshape(4, 2, 54, 1024).any(0).any(0).any(-1)


def _recovered(old, trial, repaired):
    original = _block_change(old, trial)
    affected = _block_change(trial, repaired)
    if (original & affected).any():
        raise ArithmeticError("Changed an accepted correction")
    return int(affected.sum().item())


def observe(wave, truth, engine, weights, kind, history):
    arms, cert, legacy = prior.evaluate(wave, engine, weights)
    x = wave[:, prior.START:prior.STOP].to("cuda")
    target = truth[..., prior.START:prior.STOP].to("cuda", torch.float64)

    def measure(signals):
        errors = {}
        hashes = {}
        for k, y in signals.items():
            if (y.device != torch.device("cuda:0") or not torch.isfinite(y).all()
                    or not torch.equal(y[3], x - ((y[0] + y[1]) + y[2]))):
                raise ArithmeticError("Invalid four-stem reconstruction")
            errors[k] = (y.double() - target).square().sum((1, 2)).tolist()
            hashes[k] = direction.tensor_hash(y)
        return errors, hashes

    errors, hashes = measure(arms)
    row = dict(frames=x.shape[-1], mix_energy=x.double().square().sum().item(),
               target_energy=target.square().sum((1, 2)).tolist(), errors=errors, hashes=hashes,
               certificate=cert, legacy_certificate=legacy, exact_residual=True)
    if row != history:
        raise ArithmeticError("Registered CUDA outputs, bounds or errors did not reproduce")
    baseline = arms["released"]
    added = {}
    proofs = {}
    for mode in scores.MODES:
        candidate = arms["inward" if mode == "after" else "raw"]
        added[mode], proofs[mode] = method.protect(x, baseline, candidate, mode=mode)
    values, identifiers = measure(added)
    row["errors"].update(values)
    row["hashes"].update(identifiers)
    row["proofs"] = proofs
    row["drum_hashes"] = {k: direction.tensor_hash(v[0]) for k, v in ({"released": baseline} | added).items()}
    row["recovered_blocks"] = _recovered(baseline, added["unrepaired"], added["fixed"])
    row["unchanged_accepted_blocks"] = True
    scores.validate(kind, row)
    return row


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


@torch.inference_mode()
def evaluate(p, digest, out):
    previous = historical(p)
    ref = p["reverse_endpoint"]
    weights = torch.from_numpy(load_weights(ref["path"], ref["sha256"], ref["plan_sha256"], "reverse")).to("cuda")
    engine = direction.Renderer(p)
    groups, files = {}, {}

    def cut(item, offset, history):
        require_cuda(p)
        media = engine.material(item | {"offset": offset})
        views = {}
        for kind, wave, truth in prior.waveforms(media):
            require_cuda(p)
            views[kind] = observe(wave, truth, engine, weights, kind, history["views"][kind])
        return dict(offset=offset, views=views)

    reference = p["comparison_results"]["sha256"]
    for group, items in p["held"].items():
        folder = out/group
        folder.mkdir(exist_ok=True)
        groups[group] = []
        for i, item in enumerate(items):
            require_cuda(p)
            name = f"{group}/{i:03}.json"
            path = out/name
            meta = dict(group=group, index=i, item=item, plan_sha256=digest,
                        comparison_sha256=reference, endpoint_sha256=ref["sha256"], device="cuda:0")
            with record_lock(path.with_suffix(".lock")):
                if path.exists():
                    doc = read(path)
                    if (doc.pop("content_sha256", None) != fingerprint(doc)
                            or any(doc[k] != v for k, v in meta.items())):
                        raise ValueError("Unknown saved artist result")
                else:
                    clips = [cut(item, offset, orig) for offset, orig in
                             zip(item["offsets"], previous[name], strict=True)]
                    doc = meta | dict(cuts=clips)
                    allowed(p)
                    save(path, doc | dict(content_sha256=fingerprint(doc)))
                groups[group].append(doc)
                files[name] = sha(path)
                print("Fixed Drums", group, i + 1, len(items), flush=True)
    replay = {}
    for group in scores.GROUPS:
        name = f"{group}/000.json"
        item = p["held"][group][0]
        repeat = cut(item, item["offsets"][0], previous[name][0])
        if repeat != groups[group][0]["cuts"][0]:
            raise ArithmeticError("Independent CUDA playback did not repeat")
        replay[group] = fingerprint(repeat)
    outcomes = scores.summarize(groups)
    require_cuda(p)
    if sha(p["comparison_results"]["path"]) != reference:
        raise ValueError("Earlier results changed")
    save(out/"result.json", dict(plan_sha256=digest, files=files, comparison_sha256=reference, device="cuda:0",
        optimizer_updates=0, analytic_fits=0, physical_inputs=1872, prior_controls=1872, replay_inputs=18,
        replay=replay, outcomes=outcomes, deployment_qualified=False))
    print("Development result", outcomes["qualifies"], flush=True)


def run(path, digest, out):
    p = read(path)
    validate(p, path, digest)
    require_cuda(p)
    if (out/"result.json").exists():
        raise FileExistsError("Completed assessment already exists")
    configure(scores.SEED, "cuda")
    if runtime("cuda") != p["training_runtime"]:
        raise RuntimeError("Registered GPU runtime changed")
    evaluate(p, digest, out)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with record_lock(args.output/"run.lock"):
        run(args.plan, args.sha256, args.output)


if __name__ == "__main__":
    main()
