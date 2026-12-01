"""Recover the supervised gate fit and evaluate its causal bandwidth-limited deployment."""
import argparse
import math
from pathlib import Path

import numpy as np
import torch

from . import bass_agreement, bass_agreement_training as trained, data
from .filtered_bass import BandLimitedCorrection
from .mask_teacher_training import authenticated_track, render
from .peer_readout_training import allowed, read, record_lock, save, sha

ROLES = ("release", "parent", "abrupt", "smooth", "filtered")
PANELS = ("replication", "second", "primary")


def refit(calibration, digest, study, fit_records, output):
    payload = trained.fitted_weights(calibration, digest, fit_records)
    if (payload["child_state_sha256"] != calibration["child_state_sha256"]
            or study["parent_plan_sha256"] != digest):
        raise ValueError("The filter comparison belongs to different training states")
    file = output / "weights.json"
    with record_lock(output / "fit.lock"):
        if file.exists():
            if read(file) != payload:
                raise ValueError("Stored weights differ from the supervised fit")
        else:
            save(file, payload)
        if sha(file) != study["weights_sha256"]:
            raise ValueError("Reconstructed training weights differ from the frozen readout")
    return file


@torch.inference_mode()
def artist_measurements(item, calibration, study, system, device, seen):
    release, parent, gate, correction, tracks = system
    track = authenticated_track(tracks, item, seen)
    warm = calibration["warmup_samples"]
    errors = np.zeros((5, 6))
    boundary, derivative, high_band = (np.zeros((5, 2)) for _ in range(3))
    active, signal = np.zeros(2, dtype=np.int64), np.zeros(6)
    window = torch.hann_window(2048, periodic=True, dtype=torch.float64, device=device)
    first_bin = math.ceil(4000 * 2048 / 44100)
    for offset in item["offsets"]:
        allowed(study)
        full, truth = trained.read_views(track, offset, calibration, device)
        mixture = full[..., warm:]
        extended = full[..., warm - 256:]
        base = render(parent, full, warm - 256)
        start = correction.initial_state(full.shape[0], full.device)
        filtered, smooth, _, _ = correction.variants(extended, base, *start)
        abrupt = gate(extended, base)
        drums, vocals = (render(release[s], full[:2], warm) for s in ("drums", "vocals"))
        released = render(release["bass"], full, warm)
        energy = truth.double().square().sum((1, 2))
        energy[5] = mixture[3].double().square().sum()
        signal += energy.cpu().numpy()
        slices = truth[:2, :, :176400].double().reshape(2, 2, 4, 44100)
        active += (slices.square().mean((1, 3)) >= 1e-5).sum(1).cpu().numpy()
        for i, bass in enumerate((released, base[..., 256:], abrupt[..., 256:], smooth[..., 256:], filtered[..., 256:])):
            y = trained.predictions(bass, mixture, drums, vocals)
            if not torch.equal(y[1], mixture[0] - ((drums[0] + bass[0]) + vocals[0])):
                raise ValueError("Physical Other differs from the emitted stems")
            error = y.double() - truth.double()
            errors[i] += error.square().sum((1, 2)).cpu().numpy()
            for stem in (0, 1):
                residual = error[stem]
                boundary[i, stem] += float((residual[:, 128::128] - residual[:, 127:-1:128]).square().sum())
                derivative[i, stem] += float(residual.diff(dim=-1).square().sum())
                frames = residual.unfold(-1, 2048, 1024) * window
                spectrum = torch.fft.rfft(frames)[..., first_bin:]
                high_band[i, stem] += float(spectrum.abs().square().sum())
    return {"active": active.tolist(), "signal": signal.tolist(), "error": errors.tolist(),
            "boundary": boundary.tolist(), "derivative": derivative.tolist(), "high_frequency": high_band.tolist()}


def score(calibration, study, digest, weights, output, device):
    release, parent = trained.children(calibration, device)
    manifest = calibration["manifest"]
    ds = data.load_manifest(manifest["path"], expected_sha256=manifest["sha256"], expected_split="train",
                            verify_audio_hashes=False)
    gate = bass_agreement.load_gate(weights, study["weights_sha256"], "conditional", calibration["child_state_sha256"]).to(device)
    system = (release, parent, gate, BandLimitedCorrection(gate).to(device), {t.track_id: t for t in ds.tracks})
    seen = set()
    for panel in PANELS:
        folder = output / device / panel
        folder.mkdir(exist_ok=True, parents=True)
        for i, item in enumerate(study[panel]):
            allowed(study)
            file = folder / f"{i:03d}.json"
            with record_lock(file.with_suffix(".lock")):
                identity = {**item, "plan_sha256": digest, "weights_sha256": study["weights_sha256"], "device": device}
                if file.exists():
                    stored = read(file)
                    if any(stored[k] != v for k, v in identity.items()):
                        raise ValueError("Saved artist comparison differs from its inputs")
                else:
                    save(file, identity | artist_measurements(item, calibration, study, system, device, seen))
            print(panel, i + 1, item["name"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("refit", "score", "report"))
    parser.add_argument("--calibration-plan", type=Path, required=True)
    parser.add_argument("--calibration-sha256", required=True)
    parser.add_argument("--study-plan", type=Path, required=True)
    parser.add_argument("--study-sha256", required=True)
    parser.add_argument("--fit-records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if sha(args.calibration_plan) != args.calibration_sha256 or sha(args.study_plan) != args.study_sha256:
        raise ValueError("Supply the two registered plan digests")
    calibration, study = read(args.calibration_plan), read(args.study_plan)
    if calibration["schema"] != bass_agreement.SCHEMA or study["schema"] != "band-limited-bass-agreement-screen-v1":
        raise ValueError("Unrecognized gate fitting or filter comparison plan")
    allowed(study)
    for plan in (calibration, study):
        if any(sha(k) != h for k, h in (plan["source_bindings"] | plan["input_bindings"]).items()):
            raise ValueError("A registered scientific input changed")
    fitting = {row["artist"] for row in calibration["fit"]}
    for panel in PANELS:
        artists = {row["artist"] for row in study[panel]}
        if len(artists) != len(study[panel]) or fitting & artists:
            raise ValueError("Run each comparison on artist-disjoint transfer data")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    args.output.mkdir(exist_ok=True, parents=True)
    weights = refit(calibration, args.calibration_sha256, study, args.fit_records, args.output)
    if args.stage == "score":
        score(calibration, study, args.study_sha256, weights, args.output, args.device)
    elif args.stage == "report":
        from .filtered_bass_evaluation import report
        report(study, args.study_sha256, args.output, args.device)


if __name__ == "__main__":
    main()
