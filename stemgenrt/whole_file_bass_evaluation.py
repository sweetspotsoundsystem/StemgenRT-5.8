"""Replay a registered separator over complete development recordings on one GPU."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from . import concurrent_origins as streams
from . import data
from . import inward_protected_full_songs as full
from . import rate_shift_ensemble as ensemble
from . import whole_file_bass_metrics as scores
from .peer_readout_training import allowed, read, record_lock, save, sha
from .perpendicular_bass_training import require_cuda
from .rhythm_frozen import configure_gpu


def bound(item):
    if sha(item["path"]) != item["sha256"]:
        raise ValueError("Changed playback dependency")
    return read(item["path"])


def development(p):
    """Authenticate each scheduled recording against the original development manifest."""
    item = p["valid"]
    tracks = data.load_manifest(item["path"], expected_split="valid", expected_sha256=item["sha256"],
                                verify_audio_hashes=False).tracks
    cards = [bound(x) for x in p["references"]]
    if (len(cards) != scores.RULE["expected_artists"] or len(cards) != len(tracks)
            or len({t.track_id for t in tracks}) != len(cards)
            or sum(t.effective_frames for t in tracks) != p["total_frames"]):
        raise ValueError("Unexpected development population")
    for index, (t, card) in enumerate(zip(tracks, cards, strict=True)):
        meta = card["meta"]
        if (meta["index"] != index + 1 or meta["track"] != t.track_id or meta["valid"] != item["sha256"]
                or meta["frames"] != t.effective_frames or t.effective_frames < scores.RATE
                or any(meta[k] is not False for k in ("same_name", "same_artist", "same_title"))
                or meta["files"] != {k: t.files[k].sha256 for k in ("mixture", *scores.ROLES)}
                or card["model_calls"] != 0 or card["optimizer_updates"] != 0):
            raise ValueError("Mismatched source address or overlap")
    return tracks


def validate(p, path, digest):
    if (p != read(path) or sha(path) != digest or p["schema"] != scores.SCHEMA
            or p["objective"] != scores.OBJECTIVE or p["score_device"] != "cuda" or p["fit_device"] is not None
            or p["workers"] != 1 or p["batch_size"] != 1
            or any(type(p[k]) is not int or p[k] != 0 for k in ("optimizer_updates", "analytic_fits"))):
        raise ValueError("Invalid whole-file Bass evaluation")
    allowed(p)
    control = bound(p["catalogue"])
    proof = bound(p["catalogue_proof"])
    proposal = bound(p["proposal"])
    source = p["whole_song_schedule"]
    if sha(source["plan"]) != source["sha256"]:
        raise ValueError("Original complete-song schedule changed")
    prior = read(source["plan"])
    keys = ("manifest", "valid", "models", "peers", "teacher_gain", "target_source", "reverse_endpoint",
            "gpu_uuid", "training_runtime", "seed", "initial_state_sha256", "refine_vocal_roundoff",
            "vocal_stream_block_samples", "native_graph")
    if (any(p[k] != control[k] or p[k] != prior[k] for k in keys) or p["refine_vocal_roundoff"] is not True
            or p["vocal_stream_block_samples"] != 32768 or source != control["whole_song_schedule"]
            or prior["schema"] != full.SCHEMA or not set(control["stop_files"]) <= set(p["stop_files"])
            or proof["plan_sha256"] != p["catalogue"]["sha256"] or proof["source_sha256"] != source["sha256"]
            or proof["physical_views"] != 1413 or proof["evaluated_quality"] is not True
            or proposal["plan_sha256"] != proof["plan_sha256"] or proposal["development_manifest"] != p["valid"]
            or any(proposal[k] != v for k, v in scores.RULE.items()) or proposal["model_evaluations"] != 0
            or tuple(full.pilot.ROLES) != scores.ROLES or tuple(full.pilot.KINDS) != scores.PHYSICAL
            or [0, *ensemble.OFFSETS] != scores.OBJECTIVE["origins"]):
        raise ValueError("Playback or preregistered experiment changed")
    bindings = p["source_bindings"] | p["input_bindings"]
    if (not p["source_bindings"] or not p["input_bindings"]
            or set(p["source_bindings"]) & set(p["input_bindings"])
            or any(bindings.get(k) != v for k, v in proposal["bindings"].items())
            or any(proposal["bindings"].get(x["path"]) != x["sha256"] for x in p["references"])):
        raise ValueError("Incomplete source or input binding")
    for f, h in bindings.items():
        if sha(f) != h:
            raise ValueError("Changed source or input")
    return prior, development(p)


def released(dry, actor):
    """Keep the original order, gain, alignment and reset for each sample origin."""
    x = ensemble.checked_mix(dry)
    waves = [x, *(np.pad(x, ((0, 0), (s, 0))) for s in ensemble.OFFSETS)]
    estimates = actor.render_many(waves)
    if len(estimates) != len(waves):
        raise ValueError("Unexpected number of separator outputs")
    pairs = iter(zip(waves, estimates, strict=True))

    def serve(wave):
        expected, stems = next(pairs)
        if not np.array_equal(wave, expected):
            raise ArithmeticError("Unexpected origin or waveform")
        return stems

    result = ensemble.offline_views(x, serve, ("offset",))["offset"]
    if next(pairs, None) is not None:
        raise ArithmeticError("Unused origin")
    return torch.from_numpy(result)


def physical(media, kind, device):
    if kind in scores.PHYSICAL:
        mix, truth = full.physical(media, kind)
        return mix, truth, None
    if kind not in scores.PAIRS:
        raise ValueError("Unknown physical intervention")
    role, db, sign = scores.PAIRS[kind]
    mix, second, scale = scores.method.mix_backing(media["bass"], media[role], db, sign, device)
    truth = [None] * 4
    truth[1], truth[scores.ROLES.index(role)] = media["bass"], second
    return mix, truth, scale


def fingerprint(row):
    payload = json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


@torch.inference_mode()
def evaluate(p, digest, out, prior, tracks):
    require_cuda(p)
    renderer = full.direction.Renderer(prior | dict(stop_files=p["stop_files"]))
    actor = streams.Concurrent(renderer)
    completed, items = {}, []

    def render(media, kind):
        require_cuda(p)
        mix, refs, scale = physical(media, kind, "cuda")
        stems = released(mix.numpy(), actor)
        require_cuda(p)
        return scores.measure(kind, mix, refs, stems, scale, "cuda")

    for i, track in enumerate(tracks):
        require_cuda(p)
        folder = out / f"{i:02}"
        folder.mkdir(exist_ok=True)
        media = full.studio.recording(track)
        views = {}
        for kind in scores.KINDS:
            require_cuda(p)
            key = f"{i:02}/{kind}.json"
            dest = out / key
            header = dict(kind=kind, index=i, recording=track.track_id, plan_sha256=digest,
                          reference_sha256=p["references"][i]["sha256"], device="cuda:0")
            with record_lock(dest.with_suffix(".lock")):
                if dest.exists():
                    doc = read(dest)
                    if (doc.pop("content_sha256", None) != fingerprint(doc)
                            or any(doc[k] != v for k, v in header.items())):
                        raise ValueError("Unrecognized saved waveform measurements")
                    scores.validate(kind, doc["row"])
                else:
                    doc = header | dict(row=render(media, kind))
                    require_cuda(p)
                    save(dest, doc | dict(content_sha256=fingerprint(doc)))
                views[kind] = doc["row"]
                completed[key] = sha(dest)
                print("Complete file", i + 1, kind, len(completed), flush=True)
        del media
        items.append(views)
    require_cuda(p)
    replay = {}
    media = full.studio.recording(tracks[0])
    for kind in scores.REPEAT:
        repeated = render(media, kind)
        if fingerprint(repeated) != fingerprint(items[0][kind]):
            raise ArithmeticError("Playback did not repeat exactly")
        replay[kind] = fingerprint(repeated)
    arms = {name: scores.summarize(items, name) for name in scores.method.THRESHOLDS}
    require_cuda(p)
    torch.cuda.synchronize()
    result = dict(plan_sha256=digest, files=completed, catalogue_sha256=p["catalogue"]["sha256"],
                  proposal_sha256=p["proposal"]["sha256"], device="cuda:0", optimizer_updates=0, analytic_fits=0,
                  physical_inputs=len(completed), replay=replay, totals=arms,
                  primary=scores.method.PRIMARY, retain=arms[scores.method.PRIMARY]["retain"],
                  counters=actor.counters(), deployment_qualified=False)
    save(out / "result.json", result)
    print("Whole-file development result", result["retain"], flush=True)


def run(path, digest, out):
    p = read(path)
    prior, tracks = validate(p, path, digest)
    require_cuda(p)
    if (out / "result.json").exists():
        raise FileExistsError("Refusing to replace a completed result")
    configure_gpu(p)
    evaluate(p, digest, out, prior, tracks)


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
