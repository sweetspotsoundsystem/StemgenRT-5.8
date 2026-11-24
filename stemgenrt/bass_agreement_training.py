"""Fit and score a hop-local Bass correction on aligned, artist-disjoint audio."""
import argparse
from pathlib import Path

import numpy as np
import torch

from . import bass_agreement as agreement, checkpoint, data
from .bass_mask_pilot import physical_other
from .mask_teacher_training import authenticated_track, render
from .peer_readout_training import allowed, boundary_error, energy, read, record_lock, save, sha
from .solo_guard_training import parent_model

# Per-task weights apply after pooling the aligned energy on each fitting artist.
WEIGHTS = np.array([.20, .20, .10, .10, .30, .10])
METRICS = ["Bass", "physical Other", "quiet accompaniment Bass", "quiet accompaniment Other", "isolated Bass", "absent level"]
ARMS = ("release", "parent", "scalar", "conditional")


def children(plan, device):
    release = {s: checkpoint.load_model(r["path"], expected_sha256=r["sha256"], role="ema", device=device)
               for s, r in plan["models"].items()}
    parent = parent_model(plan).eval().requires_grad_(False).to(device)
    states = {s: checkpoint.state_sha256(m.state_dict()) for s, m in (release | {"bass": parent}).items()}
    if states != plan["child_state_sha256"]:
        raise ValueError("The registered streaming specialist states differ")
    return release, parent


def read_views(track, at, plan, device):
    warm = plan["warmup_samples"]
    frames = warm + plan["scored_samples"]
    if at < 0 or at % 128 or at + frames > track.effective_frames:
        raise ValueError("Invalid physical crop")
    mix, bass, other = (data.CounterAddressedCropDataset._read(track.files[s], offset=at, frames=frames).to(device)
                        for s in ("mixture", "bass", "other"))
    absent = mix - bass
    audio = torch.stack((mix, bass + .25 * absent, bass, absent))
    truth = torch.stack((bass, other, bass, .25 * other, bass, torch.zeros_like(bass)))[..., warm:]
    return audio, truth


def predictions(bass, audio, drums, vocals):
    return torch.stack((bass[0], physical_other(audio[0], drums[0], bass[0], vocals[0]), bass[1],
                        physical_other(audio[1], drums[1], bass[1], vocals[1]), bass[2], bass[3]))


def moments(mixture, bass, original, truth):
    phi = agreement.basis(mixture, bass).double()
    # Bass correction enters the physical Other residual with the opposite sign.
    view = [0, 0, 1, 1, 2, 3]
    phi = phi[view]
    direction = (mixture - bass)[view].double().reshape(6, 2, -1, 128)
    err = (original.double() - truth.double()).reshape_as(direction)
    squared = direction.square().sum((1, 3))
    linear = (err * direction).sum((1, 3))
    linear[[1, 3]] *= -1
    gram = torch.bmm(phi.transpose(1, 2), squared[:, :, None] * phi)
    cross = (phi * linear[:, :, None]).sum(1)
    floor = mixture[view].double().square().sum((1, 2))
    return [x.cpu().numpy() for x in (gram, cross, err.square().sum((1, 2, 3)), floor)]


@torch.inference_mode()
def collect(plan, digest, output, tracks, split, device, only=None):
    release, parent = children(plan, device)
    warm = plan["warmup_samples"]
    folder = output / split
    folder.mkdir(exist_ok=True)
    gates = {}
    if split == "transfer":
        weights = output / "weights.json"
        for role in ("scalar", "conditional"):
            gates[role] = agreement.load_gate(weights, sha(weights), role, plan["child_state_sha256"]).to(device)
    seen = set()
    for i, item in enumerate(plan[split]):
        if only is not None and i != only:
            continue
        allowed(plan)
        dest = folder / f"{i:03d}.json"
        identity = {k: item[k] for k in ("id", "artist", "root", "offsets")}
        identity.update(plan_sha256=digest, device=device)
        if gates:
            identity["weights_sha256"] = sha(output / "weights.json")
        if dest.exists():
            row = read(dest)
            if any(row[k] != v for k, v in identity.items()):
                raise ValueError("Saved author or model identity differs")
            continue
        track = authenticated_track(tracks, item, seen)
        gram, cross = np.zeros((6, 5, 5)), np.zeros((6, 5))
        baseline, mix_power, signals = np.zeros(6), np.zeros(6), np.zeros(6)
        errors, boundary = np.zeros((4, 6)), np.zeros((4, 2))
        activity = np.zeros(2, dtype=np.int64)
        for at in item["offsets"]:
            allowed(plan)
            full, truth = read_views(track, at, plan, device)
            scored = full[..., warm:]
            drum, vocal = (render(release[s], full[:2], warm) for s in ("drums", "vocals"))
            base = render(parent, full, warm)
            original = predictions(base, scored, drum, vocal)
            if split == "fit":
                a, b, c, d = moments(scored, base, original, truth)
                gram += a
                cross += b
                baseline += c
                mix_power += d
                continue
            refs = truth.cpu().numpy()
            windows = refs[:2, :, :176400].reshape(2, 2, 4, 44100)
            activity += (np.square(windows, dtype=np.float64).mean(axis=(1, 3)) >= 1e-5).sum(1)
            signals += [energy(x) for x in (*refs[:5], scored[3].cpu().numpy())]
            released = render(release["bass"], full, warm)
            for j, bass in enumerate((released, base, gates["scalar"](scored, base), gates["conditional"](scored, base))):
                predicted = predictions(bass, scored, drum, vocal)
                for offset in (0, 1):
                    other = scored[offset] - ((drum[offset] + bass[offset]) + vocal[offset])
                    if not torch.equal(predicted[2 * offset + 1], other):
                        raise ValueError("Lost physical Other residual")
                vals = predicted.cpu().numpy()
                errors[j] += [energy(x.astype(np.float64) - y) for x, y in zip(vals, refs, strict=True)]
                boundary[j] += [boundary_error(x, y) for x, y in zip(vals[:2], refs[:2], strict=True)]
        if split == "fit":
            measures = {"gram": gram.tolist(), "cross": cross.tolist(),
                        "parent_error": baseline.tolist(), "input_energy": mix_power.tolist()}
        else:
            measures = {"error": errors.tolist(), "boundary": boundary.tolist(), "signal": signals.tolist(),
                        "active": activity.tolist()}
        save(dest, identity | measures)
        print(split, i + 1, item["name"], flush=True)


def records(plan, digest, output, split):
    rows, hashes = [], {}
    for i, item in enumerate(plan[split]):
        path = output / split / f"{i:03d}.json"
        row = read(path)
        if row["plan_sha256"] != digest or any(row[k] != item[k] for k in ("id", "root", "artist", "offsets")):
            raise ValueError("Stored artist observations are inconsistent")
        rows.append(row)
        hashes[path.name] = sha(path)
    return rows, hashes


def fitted_weights(plan, digest, output):
    """Reconstruct both solutions directly from the registered per-artist fitting statistics."""
    rows, hashes = records(plan, digest, output, "fit")
    roots = sorted({r["root"] for r in rows})
    gram, cross = np.zeros((5, 5)), np.zeros(5)
    for root in roots:
        members = [r for r in rows if r["root"] == root]
        for row in members:
            scale = np.maximum(np.maximum(row["parent_error"], 1e-6 * np.array(row["input_energy"])), 1e-12)
            weight = WEIGHTS / (scale * len(members) * len(roots))
            gram += np.einsum("i,ijk->jk", weight, row["gram"])
            cross += np.einsum("i,ij->j", weight, row["cross"])
    solutions = {k: agreement.constrained_fit(gram, cross, scalar=k == "scalar") for k in ("scalar", "conditional")}
    weights = {"schema": agreement.SCHEMA, "plan_sha256": digest, "fit_files": hashes,
               "child_state_sha256": plan["child_state_sha256"], "gram": gram.tolist(), "cross": cross.tolist(),
               "coefficients": {k: v[0] for k, v in solutions.items()}, "training_objective_change": {k: v[1] for k, v in solutions.items()}}
    return weights


def fit(plan, digest, output):
    weights = fitted_weights(plan, digest, output)
    path = output / "weights.json"
    if path.exists() and read(path) != weights:
        raise ValueError("Fitted training receipt changed")
    if not path.exists():
        save(path, weights)
    return weights


def report(plan, digest, output):
    rows, hashes = records(plan, digest, output, "transfer")
    weights_hash = sha(output / "weights.json")
    if any(row["weights_sha256"] != weights_hash for row in rows):
        raise ValueError("Different gate evaluated between artists")
    rows = [r for r in rows if min(r["active"]) > 0]
    roots = np.array([r["root"] for r in rows])
    strata = {s: np.flatnonzero(roots == s) for s in sorted({r["root"] for r in plan["transfer"]})}
    if len(strata) != 2 or any(len(ix) == 0 for ix in strata.values()):
        raise ValueError("Require two scoreable corpora")
    rng = np.random.default_rng(plan["seed"])
    draws = np.concatenate([rng.choice(ix, (20000, len(ix))) for ix in strata.values()], axis=1)
    errors = np.array([r["error"] for r in rows])
    signals = np.array([r["signal"] for r in rows])
    scores = np.clip(10 * np.log10((signals[:, None] + 1e-12) / (errors + 1e-12)), -60., 60.)
    boundaries = np.array([r["boundary"] for r in rows])
    effects = {}
    for arm, prior in ((3, 1), (3, 2), (3, 0), (2, 1), (1, 0)):
        delta = scores[:, arm] - scores[:, prior]
        delta[:, 5] = 10 * np.log10((errors[:, arm, 5] + 1e-12) / (errors[:, prior, 5] + 1e-12))
        joint = delta[:, :2].mean(1)
        edge = 10 * np.log10((boundaries[:, arm] + 1e-12) / (boundaries[:, prior] + 1e-12))
        effects[ARMS[arm] + "_minus_" + ARMS[prior]] = {
            "mean_db": delta.mean(0).tolist(), "joint_mean_db": float(joint.mean()),
            "joint_ci95_db": np.quantile(joint[draws].mean(1), [.025, .975]).tolist(),
            "isolated_ci95_db": np.quantile(delta[draws, 4].mean(1), [.025, .975]).tolist(),
            "per_corpus_mean_db": {s: delta[ix].mean(0).tolist() for s, ix in strata.items()},
            "boundary_error_change_db": edge.mean(0).tolist()}
    parent, scalar, release = [effects["conditional_minus_" + k] for k in ("parent", "scalar", "release")]
    checks = {"coverage": min(map(len, strata.values())) >= 8,
              "parent_solo": parent["mean_db"][4] >= .40 and parent["isolated_ci95_db"][0] > 0,
              "scalar_solo": scalar["mean_db"][4] >= .40 and scalar["isolated_ci95_db"][0] > 0,
              "parent_ordinary": min(parent["mean_db"][:2]) >= -.03 and parent["joint_mean_db"] >= -.02,
              "quiet_accompaniment": min(parent["mean_db"][2:4]) >= -.10,
              "release_stems": min(release["mean_db"][:2]) >= .05,
              "release_solo": release["mean_db"][4] >= -.10,
              "release_absent": release["mean_db"][5] <= .50,
              "absent_and_boundary": parent["mean_db"][5] <= .25 and max(parent["boundary_error_change_db"]) <= .25}
    save(output / "result.json", {"plan_sha256": digest, "weights_sha256": weights_hash, "transfer_files": hashes,
         "metrics": METRICS, "scoreable_artists": len(rows), "per_corpus": {k: len(v) for k, v in strata.items()},
         "effects": effects, "checks": checks, "advance_to_development": all(checks.values())})
    print("Conditional versus parent", parent["mean_db"], checks, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("statistics", "fit", "transfer", "report"))
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--device", choices=("cuda", "cpu"), required=True)
    args = cli.parse_args()
    plan = read(args.plan)
    if sha(args.plan) != args.plan_sha256 or plan["schema"] != agreement.SCHEMA:
        raise ValueError("Incorrect gate plan")
    allowed(plan)
    if any(sha(p) != h for p, h in (plan["source_bindings"] | plan["input_bindings"]).items()):
        raise ValueError("A frozen gate input changed")
    fit_artists = {r["artist"] for r in plan["fit"]}
    transfer_artists = {r["artist"] for r in plan["transfer"]}
    if (fit_artists & transfer_artists or len(fit_artists) != len(plan["fit"]) or
            len(transfer_artists) != len(plan["transfer"]) or (plan["warmup_samples"], plan["scored_samples"]) != (88064, 176512)):
        raise ValueError("Require artist-disjoint fitting and transfer")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(exist_ok=True, parents=True)
    with record_lock(args.output / "run.lock"):
        identity = args.output / "identity.json"
        if identity.exists() and read(identity) != {"plan_sha256": args.plan_sha256}:
            raise ValueError("Output belongs to a different registered plan")
        if not identity.exists():
            save(identity, {"plan_sha256": args.plan_sha256})
        if args.stage in ("statistics", "transfer"):
            if args.device != plan["render_device"]:
                raise ValueError("Use the registered rendering device")
            manifest = plan["manifest"]
            source = data.load_manifest(manifest["path"], expected_sha256=manifest["sha256"], expected_split="train",
                                        verify_audio_hashes=False)
            tracks = {t.track_id: t for t in source.tracks}
            if args.stage == "transfer":
                fit(plan, args.plan_sha256, args.output)
            collect(plan, args.plan_sha256, args.output, tracks, "fit" if args.stage == "statistics" else "transfer", args.device)
        elif args.stage == "fit":
            fit(plan, args.plan_sha256, args.output)
        else:
            report(plan, args.plan_sha256, args.output)

if __name__ == "__main__":
    main()
