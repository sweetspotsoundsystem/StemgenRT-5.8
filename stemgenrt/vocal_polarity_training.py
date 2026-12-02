"""Recoverable artist-level calibration of the signed vocal encoder inputs."""
import argparse
from pathlib import Path

import numpy as np

from . import checkpoint, data, vocal_continuation_training as scoring
from . import vocal_polarity as polarity, vocal_symmetry_evaluation as evaluation
from .joint_teacher_training import configure
from .mask_teacher_training import render
from .peer_readout_training import allowed, read, record_lock, save, sha
from .vocal_symmetry_training import systems

CONTRASTS = (("fitted", "filtered"), ("exact", "filtered"), ("polarity", "filtered"),
             ("fitted", "polarity"), ("fitted", "exact"), ("fitted", "release"))


def observe(p, digest, out, panel, device, shard):
    tracks, released_bass, drums, bass, parent = systems(p, device)
    if panel == "development":
        source = p["valid"]
        corpus = data.load_manifest(source["path"], expected_split="valid", expected_sha256=source["sha256"],
                                    verify_audio_hashes=False)
        tracks = {track.track_id: track for track in corpus.tracks}
    if panel == "fit":
        strengths = {polarity.label(s): s for s in polarity.STRENGTHS}
        networks = {s: polarity.fold(parent, s) if s else parent for s in polarity.STRENGTHS}
        endpoint_sha = None
    else:
        endpoint = out / "endpoint.json"
        endpoint_sha = sha(endpoint)
        trained = read(endpoint)
        if trained["plan_sha256"] != digest:
            raise ValueError("Vocal encoder fit belongs to a different plan")
        strengths = {"filtered": 0.}
        networks = {0.: parent}
        for arm in polarity.ARMS:
            model = polarity.deploy(parent, p["peers"], endpoint, endpoint_sha, arm)
            strength = trained["arms"][arm]["strength"]
            strengths[arm] = strength
            networks[strength] = model
    roles = {name: networks[s] for name, s in strengths.items()}
    if panel != "fit":
        roles["polarity"] = parent

    def estimates(audio, warm):
        voices = {s: render(model, audio, warm) for s, model in networks.items()}
        output = {name: voices[s] for name, s in strengths.items()}
        if panel != "fit":
            output["polarity"] = .5 * (voices[0.] - render(parent, -audio, warm))
        return output

    all_systems = (tracks, released_bass, drums, bass, roles)
    target = out / panel / device
    target.mkdir(parents=True, exist_ok=True)
    seen = set()
    for i, item in enumerate(p[panel]):
        if i % shard[1] != shard[0]:
            continue
        allowed(p)
        f = target / f"{i:03d}.json"
        key = dict(item, plan_sha256=digest, endpoint_sha256=endpoint_sha, device=device)
        with record_lock(f.with_suffix(".lock")):
            if f.exists():
                row = read(f)
                if any(row.get(k) != v for k, v in key.items()) or row["roles"] != ["release", *roles]:
                    raise ValueError("Existing vocal encoder observation has a different identity")
            else:
                track = tracks[item["id"]]
                scoring.check_track(track, item)
                row = scoring.measure(p, track, item, all_systems, seen, device, render_vocals=estimates)
                save(f, key | row)
        print(panel, i + 1, item["artist"], flush=True)


def fit(p, digest, out):
    rows, files = [], {}
    for i, item in enumerate(p["fit"]):
        f = out / "fit" / p["fit_device"] / f"{i:03d}.json"
        row = read(f)
        key = dict(item, plan_sha256=digest, endpoint_sha256=None, device=p["fit_device"])
        if (any(row.get(k) != v for k, v in key.items())
                or row["roles"] != ["release", *map(polarity.label, polarity.STRENGTHS)]):
            raise ValueError("Fitting requires the complete original artist measurements")
        values = np.asarray(row["errors"])
        if values.shape != (len(row["roles"]), len(scoring.METRICS)) or not np.all(np.isfinite(values) & (values >= 0)):
            raise ValueError("Invalid vocal error observations")
        files[f.name] = sha(f)
        rows.append(row)
    selected, curve = polarity.choose(rows, {r["root"] for r in p["fit"]}, scoring.delta)
    parent = systems(p, "cpu")[-1]
    arms = {}
    for name, strength in (("fitted", selected), ("exact", 1.)):
        model = polarity.fold(parent, strength)
        arms[name] = {"strength": strength, "state_sha256": checkpoint.state_sha256(model.state_dict())}
    result = {"schema": polarity.SCHEMA, "plan_sha256": digest, "peers": p["peers"], "arms": arms,
              "fit_curve": curve, "fit_artist_files": files, "active_fit_artists":sum(min(r["active"]) > 0 for r in rows)}
    f = out / "endpoint.json"
    if f.exists() and read(f) != result:
        raise ValueError("A sealed vocal encoder fit changed")
    save(f, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("observe", "fit", "report"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--panel", choices=("fit", "transfer", "development"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--shard", nargs=2, type=int, metavar=("INDEX", "COUNT"), default=(0, 1))
    args = parser.parse_args()
    p = read(args.plan)
    train_artists = {r["artist"] for r in p["fit"]}
    if (sha(args.plan) != args.sha256 or p["schema"] != polarity.SCHEMA or tuple(p["strengths"]) != polarity.STRENGTHS
            or any(len({r["artist"] for r in p[k]}) != len(p[k]) for k in ("fit", "transfer", "development"))
            or any(train_artists & {r["artist"] for r in p[k]} for k in ("transfer", "development"))
            or any(sha(f) != h for f, h in (p["source_bindings"] | p["input_bindings"]).items())):
        raise ValueError("Vocal encoder protocol, artist split or bound inputs changed")
    allowed(p)
    if args.stage == "observe":
        if (args.panel is None or not 0 <= args.shard[0] < args.shard[1]
                or args.panel == "fit" and args.device != p["fit_device"]):
            parser.error("Supply a registered observation panel, device and shard")
    elif args.panel is not None or tuple(args.shard) != (0, 1):
        parser.error("Panel and shard apply only to observation")
    configure(p["seed"], args.device if args.stage == "observe" else "cpu")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == "observe":
        observe(p, args.sha256, args.output, args.panel, args.device, args.shard)
    elif args.stage == "fit":
        with record_lock(args.output / "fit.lock"):
            print(fit(p, args.sha256, args.output)["arms"], flush=True)
    else:
        with record_lock(args.output / "report.lock"):
            evaluation.report(p, args.sha256, args.output, args.device, roles=("fitted",), contrasts=CONTRASTS)
