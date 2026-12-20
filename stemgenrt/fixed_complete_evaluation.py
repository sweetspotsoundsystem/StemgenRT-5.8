"""Evaluate the frozen fixed-Drums guard against five historical full-song renders."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from . import fixed_complete as audio
from . import fixed_complete_metrics as scores
from . import full_song_replay as replay
from . import inward_protected_full_songs as full
from .peer_readout_training import allowed, read, record_lock, save, sha
from .perpendicular_bass_training import require_cuda
from .rhythm_frozen import configure_gpu


def fingerprint(data):
    payload = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def bound(entry, digest, inputs):
    path = Path(entry["path"])
    if entry["sha256"] != digest or inputs.get(str(path)) != digest or sha(path) != digest:
        raise ValueError("Unverified historical input")
    return read(path)


def controls(p, prior, result):
    directory = Path(p["reference"]["path"]).parent
    groups = scores.RULE["groups"]
    records = {}
    if len(result["files"]) != sum(groups.values()):
        raise ValueError("Incomplete archived catalogue")
    for group, count in groups.items():
        panel = prior["assessments"][group]
        if (len(panel["songs"]) != count
                or panel["equal_corpus_weight"] != (group in scores.RULE["equal_collections"])):
            raise ValueError("Recordings or catalogue weights changed")
        samples = 0
        for i, item in enumerate(panel["songs"]):
            key = f"{group}/{i:03}.json"
            file = directory / key
            checksum = result["files"][key]
            if p["input_bindings"].get(str(file)) != checksum or sha(file) != checksum:
                raise ValueError("A full-song reference changed")
            record = read(file)
            if (record["plan_sha256"] != scores.SOURCE or record["item"] != item
                    or record["device"] != "cuda:0" or set(record["views"]) != set(full.pilot.KINDS)
                    or record["endpoint_sha256"] != p["reverse_endpoint"]["sha256"]):
                raise ValueError("Changed recorded control identity")
            natural = record["views"]["natural"]
            samples += natural["frames"]
            records[key] = natural
        if samples != scores.RULE["group_frames"][group]:
            raise ValueError("Song length changed")
    return records


def validate(p, path, digest):
    if (sha(path) != digest or read(path) != p or p["schema"] != scores.RULE["schema"]
            or p["objective"] != scores.RULE or p["score_device"] != "cuda" or p["fit_device"] is not None
            or p["seed"] != scores.RULE["seed"] or p["workers"] != 1 or p["batch_size"] != 1
            or any(type(p[k]) is not int or p[k] != 0 for k in ("optimizer_updates", "analytic_fits"))):
        raise ValueError("Expected the frozen evaluation and a single CUDA device")
    allowed(p)
    inputs = p["input_bindings"]
    source = p["source_bindings"]
    if not inputs or not source or set(inputs) & set(source):
        raise ValueError("Incomplete or overlapping source and input bindings")
    proposal = bound(p["proposal"], scores.PROTOCOL, inputs)
    base = bound(p["catalogue"], scores.CATALOGUE, inputs)
    prior = bound(p["original_schedule"], scores.SOURCE, inputs)
    report = bound(p["reference"], scores.REFERENCE, inputs)
    proof = bound(p["catalogue_proof"], p["catalogue_proof"]["sha256"], inputs)
    fast = bound(p["schedule_proof"], base["replay"]["proof_sha256"], inputs)
    pilot = bound(p["pilot"], scores.PILOT, inputs)
    if (proposal["rule"] != scores.RULE or proposal["measured_new_complete_recordings"] != 0
            or proposal["catalogue"] != scores.CATALOGUE or proposal["prior"] != scores.SOURCE
            or proposal["pilot"] != scores.PILOT or proposal["results"] != scores.REFERENCE
            or len(proposal["bindings"]) != 172
            or any(inputs.get(k) != d for k, d in proposal["bindings"].items())
            or proposal["bindings"].get(p["catalogue_proof"]["path"]) != p["catalogue_proof"]["sha256"]):
        raise ValueError("Protocol or supporting results changed")
    keys = ("manifest", "valid", "models", "peers", "teacher_gain", "target_source", "reverse_endpoint",
            "gpu_uuid", "training_runtime", "seed", "initial_state_sha256", "refine_vocal_roundoff",
            "vocal_stream_block_samples", "native_graph", "assessments")
    if (any(p[k] != prior[k] or p[k] != base[k] for k in keys)
            or not set(base["stop_files"] + prior["stop_files"] + pilot["stop_files"]) <= set(p["stop_files"])
            or base["whole_song_schedule"]["sha256"] != scores.SOURCE or prior["schema"] != full.SCHEMA
            or p["reverse_endpoint"] != pilot["reverse_endpoint"] or p["refine_vocal_roundoff"] is not True
            or tuple(full.pilot.ROLES) != scores.ROLES or list(full.ARMS) != scores.RULE["recorded_controls"]
            or p["vocal_stream_block_samples"] != audio.STEP or full.BLOCK != audio.STEP
            or inputs.get(p["reverse_endpoint"]["path"]) != p["reverse_endpoint"]["sha256"]):
        raise ValueError("The model, segmentation or historical signal path changed")
    if (proof["plan_sha256"] != scores.CATALOGUE or proof["source_sha256"] != scores.SOURCE
            or proof["whole_result_sha256"] != scores.REFERENCE or proof["physical_views"] != 1413
            or proof["evaluated_quality"] is not True or proof["deployment_qualified"] is not False
            or report["plan_sha256"] != scores.SOURCE or report["qualifies"] is not True
            or fast["source_sha256"] != scores.SOURCE or not fast["permit_continuation"]
            or fast["selected"] != scores.RULE["schedule"] or fast["whole_views"] != 10):
        raise ValueError("Missing comparison playback evidence")
    for name, checksum in (inputs | source).items():
        if sha(name) != checksum:
            raise ValueError("An input or source changed")
    return prior, controls(p, prior, report)


def metadata(p, digest, group, index, item, key):
    ref = str(Path(p["reference"]["path"]).parent / key)
    return dict(plan_sha256=digest, group=group, index=index, item_sha256=fingerprint(item),
                device="cuda:0", reference_sha256=p["input_bindings"][ref],
                endpoint_sha256=p["reverse_endpoint"]["sha256"])


def checked(doc, expected, previous):
    if (set(doc) != set(expected) | {"record", "content_sha256"}
            or any(doc[k] != v for k, v in expected.items())
            or doc["content_sha256"] != fingerprint({k: v for k, v in doc.items() if k != "content_sha256"})):
        raise ValueError("Unknown recording, scope or method")
    return scores.observation(doc["record"], previous)


@torch.inference_mode()
def evaluate(p, digest, out, prior, history):
    require_cuda(p)
    render = full.direction.Renderer(prior | dict(stop_files=p["stop_files"]))
    engine = replay.Engine(render, scores.RULE["schedule"])
    weights = full.load_weights(prior)
    files, repeats, groups = {}, {}, {}
    for group, count in scores.RULE["groups"].items():
        groups[group] = []
        (out / group).mkdir(exist_ok=True)
        for i, item in enumerate(prior["assessments"][group]["songs"]):
            require_cuda(p)
            key = f"{group}/{i:03}.json"
            dest = out / key
            old = history[key]
            meta = metadata(p, digest, group, i, item, key)
            with record_lock(dest.with_suffix(".lock")):
                media = None
                if dest.is_file():
                    doc = read(dest)
                else:
                    media = full.material(prior, group, item, render)
                    wave, refs = full.physical(media, "natural")
                    rec = audio.measure(p, engine, wave, refs, weights, old)
                    body = meta | dict(record=rec)
                    doc = body | dict(content_sha256=fingerprint(body))
                    require_cuda(p)
                    save(dest, doc)
                    del wave, refs
                groups[group].append((item["root"], checked(doc, meta, old)))
                files[key] = sha(dest)
                if i == 0:
                    if media is None:
                        media = full.material(prior, group, item, render)
                    wave, refs = full.physical(media, "natural")
                    repeat = audio.measure(p, engine, wave, refs, weights, old)
                    if repeat != doc["record"]:
                        raise ArithmeticError("Complete-song repeat changed")
                    repeats[group] = fingerprint(repeat)
                    del wave, refs
                del media
            print("Complete recording", group, i + 1, count, flush=True)
    outcome = scores.summarize(groups)
    require_cuda(p)
    save(out / "result.json", dict(plan_sha256=digest, files=files, repeats=repeats, outcomes=outcome,
         device="cuda:0", physical_inputs=len(files), prior_controls=len(history), repeat_inputs=len(repeats),
         optimizer_updates=0, analytic_fits=0, deployment_qualified=False))
    print("Fixed Drums whole-song comparison", outcome["qualifies"], flush=True)


def run(path, digest, out):
    p = read(path)
    prior, history = validate(p, path, digest)
    require_cuda(p)
    if (out / "result.json").exists():
        raise FileExistsError("Refusing to replace a completed result")
    configure_gpu(p)
    evaluate(p, digest, out, prior, history)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with record_lock(args.output / "run.lock"):
        run(args.plan, args.sha256, args.output)


if __name__ == "__main__":
    main()
