"""Evaluate early and final-residual scheduling of the same trained vocal model."""
import argparse
import os
from pathlib import Path

import torch

from . import fader_null, instrument_vocal_training as scoring, parallel_residual_vocals as model
from . import stereo_wiener_training as study, vocal_correction_shrinkage as shrink
from .bandwise_drum_blend import teacher_gain
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, save, sha
from .vocal_symmetry_training import systems


def measure(peers, mix, truth, start, device, donor, bass_gain, knots):
    leaves, outputs, cert = model.signals(peers, mix, device, bass_gain, donor, knots)
    rows = scoring.score_signals(leaves, mix, truth, start, device, vocal_outputs=outputs)
    for i, row in enumerate(rows):
        row.update(bounds={k: v[i].tolist() for k, v in cert.items()}, verified_hops=(mix.shape[-1]+127)//128)
    return rows


def criteria(panels):
    baseline = panels["transfer"]["parallel_vs_teacher"]
    matched = panels["transfer"]["parallel_vs_serial"]
    dev = panels["development"]["parallel_vs_serial"]["vocals"]["mean"]
    def above(table, field, margin):
        value = table[field]["mean"]
        return value is not None and value >= margin
    def lower(table, field, margin):
        value = table[field]["ci95"][0]
        return value is not None and value >= margin
    return dict(other=above(baseline, "other", .040) and baseline["other"]["ci95"][0] > 0,
                vocals=above(baseline, "vocals", .005), four=above(baseline, "four_stems", .010),
                matched_vocal=above(matched, "vocals", -.005) and lower(matched, "vocals", -.015),
                matched_other=above(matched, "other", -.010) and lower(matched, "other", -.025),
                development=dev is not None and dev >= -.015,
                interventions=all(above(baseline, k, -.05) for k in study.KINDS[1:]),
                drums_bass_exact=all(baseline[k]["mean"] == 0 for k in ("drums", "bass")))


def report(p, digest, out):
    pairs = [(a, b) for a in model.ARMS for b in ("teacher", "parent")]
    pairs += [("parallel", "serial"), ("teacher", "parent")]
    panels, files, coverage, cert = study.summarize_results(p, digest, out, model.ARMS, pairs)
    checks = criteria(panels)
    checks["per_hop_bounds"] = all(v["hops_per_arm"] > 0 for v in cert.values())
    save(out/"result.json", dict(plan_sha256=digest, endpoint_sha256=sha(out/"endpoint.json"),
         panels=panels, files=files, coverage=coverage, certificates=cert, criteria=checks,
         optimizer_updates=0, score_device="cuda:0", qualifies=all(checks.values())))
    print("Matched acoustic comparison", checks, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("prepare", "score", "report"))
    ap.add_argument("--panel", choices=("development", "transfer"))
    for field in ("plan", "output"):
        ap.add_argument("--"+field, required=True, type=Path)
    ap.add_argument("--sha256", required=True)
    a = ap.parse_args()
    p = read(a.plan)
    if (sha(a.plan) != a.sha256 or p["schema"] != model.SCHEMA or p["score_device"] != "cuda"
            or p["optimizer_updates"] != 0 or (a.stage == "score") != (a.panel is not None)
            or any(sha(f) != v for f, v in (p["source_bindings"] | p["input_bindings"]).items())):
        raise ValueError("Changed parallel vocal experiment, schedule or stage")
    allowed(p)
    a.output.mkdir(exist_ok=True, parents=True)
    if a.stage == "report":
        report(p, a.sha256, a.output)
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES") != p["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("The registered GPU is unavailable")
    configure(p["seed"], "cuda")
    if runtime("cuda") != p["training_runtime"] or teacher_gain(p, "cuda") != p["teacher_gain"]:
        raise ValueError("Changed GPU runtime or cooperative Bass weights")
    ref = p["shrinkage"]
    knots = model.load_settings(p, ref["checkpoint"], ref["checkpoint_sha256"], "cuda")
    ep = a.output/"endpoint.json"
    endpoint = dict(plan_sha256=a.sha256, score_device="cuda:0", optimizer_updates=0, source=p["projected_reference"],
                    calibrated_source=ref, knots=knots.tolist(), arms=list(model.ARMS), graphs=p["parallel_graphs"])
    if a.stage == "prepare":
        if ep.exists() and read(ep) != endpoint:
            raise ValueError("Different frozen parallel vocal endpoint")
        save(ep, endpoint)
        return
    if read(ep) != endpoint:
        raise ValueError("The original calibrated caller changed before scoring")
    children = systems(p, "cuda")
    peers = fader_null.peer_models(children)
    donor = shrink.source(p, peers)
    device = next(peers.parameters()).device
    scoring.score_panel(p, a.sha256, a.output, children, a.panel, device,
                        lambda m, t, s: measure(peers, m, t, s, device, donor, p["teacher_gain"], knots),
                        interventions=study.views, kinds=study.KINDS)


if __name__ == "__main__":
    main()
