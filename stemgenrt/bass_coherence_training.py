"""Collect artist-balanced normal equations and compare the two fixed coherence readouts."""
import argparse
import math
from pathlib import Path
import tempfile

import numpy as np
import torch

from . import bass_agreement_training as aligned, bass_coherence as method, data
from .mask_teacher_training import authenticated_track, render
from .peer_readout_training import allowed, read, record_lock, save, sha

PREFIX = 1536
TASK_WEIGHTS = np.array([.30, .30, .075, .075, .15, .10])
VIEW = (0, 0, 1, 1, 2, 3)
ARMS = ("release", "parent", "magnitude", "signed")


def load_streams(plan, device):
    release, parent = aligned.children(plan, device)
    m = plan["manifest"]
    corpus = data.load_manifest(m["path"], expected_split="train", expected_sha256=m["sha256"], verify_audio_hashes=False)
    return release, parent, {t.track_id: t for t in corpus.tracks}


def windows(plan, item, device, streams, seen, *, release_anchor):
    release, parent, library = streams
    track = authenticated_track(library, item, seen)
    warm = plan["warmup_samples"]
    if warm < PREFIX or warm % 128 or plan["scored_samples"] < 4*44100 or plan["scored_samples"] % 128:
        raise ValueError("Require aligned model history and at least four seconds of scored audio")
    for offset in item["offsets"]:
        allowed(plan)
        full, truth = aligned.read_views(track, offset, plan, device)
        x = full[..., warm-PREFIX:]
        stems = [render(child, full, warm-PREFIX) for child in (release["drums"], parent, release["vocals"])]
        release_bass = render(release["bass"], full, warm) if release_anchor else None
        yield x, torch.stack(stems, 1), truth, release_bass


def examples(bass, x, dbv):
    drums, vocals = dbv[:, 0, :, PREFIX:], dbv[:, 2, :, PREFIX:]
    return aligned.predictions(bass, x[..., PREFIX:], drums, vocals)


def artist_statistics(plan, item, device, streams, seen):
    gram = {k: np.zeros((6, 8, 8)) for k in method.WEIGHT_COLUMNS}
    cross = {k: np.zeros((6, 8)) for k in gram}
    error, mixture_power = np.zeros(6), np.zeros(6)
    features = method.CoherenceFeatures().to(device)
    for x, dbv, truth, _ in windows(plan, item, device, streams, seen, release_anchor=False):
        carriers, curves, *_ = features(x, dbv, *features.initial_state(x.shape[0], x.device))
        base = examples(dbv[:, 1, :, PREFIX:], x, dbv).double() - truth.double()
        error += base.square().sum((1, 2)).cpu().numpy()
        mixture_power += x[list(VIEW), :, PREFIX:].double().square().sum((1, 2)).cpu().numpy()
        base[[1, 3]] *= -1  # Adding Bass subtracts the identical waveform from physical Other.
        for arm in gram:
            design = method.design(carriers[..., PREFIX:], curves[:, PREFIX:], arm)
            for task, view in enumerate(VIEW):
                mat = design[view].reshape(-1, 8).double()
                gram[arm][task] += (mat.T @ mat).cpu().numpy()
                cross[arm][task] += (mat.T @ base[task].reshape(-1)).cpu().numpy()
    return {"gram": {k: v.tolist() for k, v in gram.items()}, "cross": {k: v.tolist() for k, v in cross.items()},
            "parent_error": error.tolist(), "mixture_power": mixture_power.tolist()}


def identity(item, digest, device):
    return {**item, "plan_sha256": digest, "device": device}


def match(row, expected):
    if any(row.get(k) != v for k, v in expected.items()):
        raise ValueError("Stored record differs from the registered artist, model or device")


def fit(plan, digest, directory):
    fit_files, strata = {}, {}
    for i, item in enumerate(plan["fit"]):
        path = directory / "fit" / f"{i:03d}.json"
        row = read(path)
        match(row, identity(item, digest, plan["fit_device"]))
        fit_files[path.name] = sha(path)
        norm = np.maximum.reduce((np.asarray(row["parent_error"]), 1e-6*np.asarray(row["mixture_power"]), np.full(6, 1e-12)))
        normalized = TASK_WEIGHTS / norm
        values = {k: (np.einsum("i,ijk->jk", normalized, row["gram"][k]),
                      np.einsum("i,ij->j", normalized, row["cross"][k])) for k in method.WEIGHT_COLUMNS}
        strata.setdefault(item["root"], []).append(values)
    if len(strata) != 2 or any(not group for group in strata.values()):
        raise ValueError("Both registered training corpora need fitting records")
    equations, solutions = {}, {}
    for arm in method.WEIGHT_COLUMNS:
        gram, cross = (np.mean([np.mean([row[arm][i] for row in group], axis=0) for group in strata.values()], axis=0)
                       for i in (0, 1))
        equations[arm] = {"gram": gram.tolist(), "cross": cross.tolist()}
        solutions[arm] = method.solve_box(gram, cross)
    payload = {"schema": method.SCHEMA, "plan_sha256": digest, "child_state_sha256": plan["child_state_sha256"],
               "fit_files": fit_files, "equations": equations, "solutions": solutions}
    path = directory / "weights.json"
    with record_lock(directory/"fit.lock"):
        if path.exists():
            if read(path) != payload:
                raise ValueError("A completed fit differs from its decoded fitting records")
        else:
            save(path, payload)
    return path


def artist_scores(plan, item, device, streams, seen, readouts):
    errors, signal, activity = np.zeros((4, 6)), np.zeros(6), np.zeros(2, dtype=np.int64)
    boundary, high_band = np.zeros((4, 2)), np.zeros((4, 2))
    taper = torch.hann_window(2048, periodic=True, dtype=torch.float64, device=device)
    first_bin = math.ceil(4000*2048/44100)
    for x, dbv, truth, anchor in windows(plan, item, device, streams, seen, release_anchor=True):
        power = truth.double().square().sum((1, 2))
        power[5] = x[3, :, PREFIX:].double().square().sum()
        signal += power.cpu().numpy()
        blocks = truth[:2, :, :4*44100].double().reshape(2, 2, 4, 44100)
        activity += (blocks.square().mean((1, 3)) >= 1e-5).sum(1).cpu().numpy()
        bass = [anchor, dbv[:, 1, :, PREFIX:]]
        for role in ARMS[2:]:
            model = readouts[role]
            output, *_ = model(x, dbv, *model.initial_state(x.shape[0], x.device))
            if (not torch.equal(output[:, 0], dbv[:, 0]) or not torch.equal(output[:, 2], dbv[:, 2])
                    or not torch.equal(output[:, 3], x - ((output[:, 0]+output[:, 1])+output[:, 2]))):
                raise RuntimeError("Peer preservation or exact physical Other reconstruction failed")
            bass.append(output[:, 1, :, PREFIX:])
        for i, value in enumerate(bass):
            err = examples(value, x, dbv).double() - truth.double()
            errors[i] += err.square().sum((1, 2)).cpu().numpy()
            boundary[i] += (err[:2, :, 128::128] - err[:2, :, 127:-1:128]).square().sum((1, 2)).cpu().numpy()
            spectrum = torch.fft.rfft(err[:2].unfold(-1, 2048, 1024)*taper)
            high_band[i] += spectrum[..., first_bin:].abs().square().sum((1, 2, 3)).cpu().numpy()
    return {"error": errors.tolist(), "signal": signal.tolist(), "active": activity.tolist(),
            "boundary": boundary.tolist(), "high_frequency": high_band.tolist()}


@torch.inference_mode()
def collect(plan, digest, directory, device, stage):
    fitting = stage == "statistics"
    if fitting and device != plan["fit_device"]:
        raise ValueError("The fitting accumulation device is fixed in the plan")
    group = "fit" if fitting else "transfer"
    target = directory / group if fitting else directory / group / device
    target.mkdir(parents=True, exist_ok=True)
    streams = load_streams(plan, device)
    seen, models, weight_id = set(), {}, {}
    if not fitting:
        weights = fit(plan, digest, directory)
        weight_id = {"weights_sha256": sha(weights)}
        models = {role: method.load_readout(weights, weight_id["weights_sha256"], role, plan["child_state_sha256"]).to(device)
                  for role in ARMS[2:]}
    for i, item in enumerate(plan[group]):
        allowed(plan)
        path = target/f"{i:03d}.json"
        inputs = identity(item, digest, device) | weight_id
        with record_lock(path.with_suffix(".lock")):
            if path.exists():
                match(read(path), inputs)
            else:
                measurements = (artist_statistics(plan, item, device, streams, seen) if fitting
                                else artist_scores(plan, item, device, streams, seen, models))
                save(path, inputs | measurements)
        print(stage, i+1, item["name"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("statistics", "fit", "transfer", "report", "export"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--arm", choices=tuple(method.WEIGHT_COLUMNS), default="signed")
    args = parser.parse_args()
    plan = read(args.plan)
    if sha(args.plan) != args.sha256 or plan["schema"] != method.SCHEMA:
        raise ValueError("Unexpected experiment plan")
    allowed(plan)
    if any(sha(k) != h for k, h in (plan["source_bindings"]|plan["input_bindings"]).items()):
        raise ValueError("A frozen source or input changed")
    artists = [r["artist"] for r in plan["fit"] + plan["transfer"]]
    if len(artists) != len(set(artists)):
        raise ValueError("Use disjoint fitting and transfer artists")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage in ("statistics", "transfer"):
        collect(plan, args.sha256, args.output, args.device, args.stage)
        return
    weights = fit(plan, args.sha256, args.output)
    if args.stage == "report":
        from .bass_coherence_evaluation import report
        report(plan, args.sha256, args.output, args.device)
    elif args.stage == "export":
        destination = args.output / ("export-" + args.arm)
        with tempfile.TemporaryDirectory(dir=args.output) as temp:
            pack = Path(temp)/"export"
            pack.mkdir()
            model = method.load_readout(weights, sha(weights), args.arm, plan["child_state_sha256"])
            item = method.export_readout(model, pack/"model.onnx")
            save(pack/"model.json", item | {"weights_sha256": sha(weights), "plan_sha256": args.sha256,
                                             "child_state_sha256": plan["child_state_sha256"]})
            pack.rename(destination)


if __name__ == "__main__":
    main()
