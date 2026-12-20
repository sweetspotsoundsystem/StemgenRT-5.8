"""Confirm the early residual vocal schedule on the same fixed 295 catalogue recordings."""
import argparse
import os
from pathlib import Path

import torch

from . import fader_null, parallel_residual_vocals as model, parallel_vocal_evaluation as screen
from . import shrinkage_catalogues as catalog, stereo_wiener_training as study, vocal_correction_shrinkage as shrink
from .bandwise_drum_blend import teacher_gain
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, save, sha
from .vocal_symmetry_training import systems

SCHEMA = "parallel-vocal-catalogues-v1"


def check_source(p):
    ref = p["parallel_source"]
    if sha(ref["plan"]) != ref["plan_sha256"] or sha(ref["result"]) != ref["result_sha256"] or sha(ref["native"]) != ref["native_sha256"]:
        raise ValueError("Changed transfer comparison or physical streaming evidence")
    old = read(ref["plan"])
    result, native = read(ref["result"]), read(ref["native"])
    if (old["schema"] != model.SCHEMA or not result["qualifies"] or result["plan_sha256"] != ref["plan_sha256"]
            or native["plan_sha256"] != ref["plan_sha256"] or native["alignment_samples_saved"] != 128
            or not native["one_frame_impulse"] or not native["exact_residual"]
            or any(p[k] != old[k] for k in ("teacher", "peers", "shrinkage", "parallel_graphs", "projected_reference", "training_runtime"))):
        raise ValueError("The registered prerequisite for a catalogue replay was not met")
    return old


def criteria(base, serial):
    def at_least(table, key, mean, lower=None):
        v = table[key]
        return (v["mean"] is not None and v["mean"] >= mean and
                (lower is None or v["ci95"][0] is not None and v["ci95"][0] >= lower))
    return dict(other=at_least(base, "other", .030) and base["other"]["ci95"][0] > 0,
                four=at_least(base, "four_stems", .008), vocals=at_least(base, "vocals", -.010, -.025),
                matched_vocal=at_least(serial, "vocals", -.005, -.015), matched_other=at_least(serial, "other", -.010, -.025),
                interventions=all(at_least(base, k, -.05) for k in study.KINDS[1:]),
                drums_bass_exact=all(base[k]["mean"] == 0 for k in ("drums","bass")), per_hop_bounds=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("score", "report"))
    ap.add_argument("--panel", choices=catalog.PANELS)
    ap.add_argument("--plan", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--sha256", required=True)
    a = ap.parse_args()
    p = read(a.plan)
    if (sha(a.plan) != a.sha256 or p["schema"] != SCHEMA or p["score_device"] != "cuda" or p["optimizer_updates"] != 0
            or (a.stage == "score") != (a.panel is not None) or any(sha(f) != h for f,h in (p["input_bindings"] | p["source_bindings"]).items())):
        raise ValueError("Changed parallel vocal catalogue plan or registered inputs")
    allowed(p)
    old = check_source(p)
    a.output.mkdir(exist_ok=True, parents=True)
    if a.stage == "report":
        pairs = [(arm, role) for arm in model.ARMS for role in ("teacher", "parent")]
        pairs += [("parallel", "serial"), ("teacher", "parent")]
        panels, coverage, files, tails = catalog.summarize(p, a.sha256, a.output, model.ARMS, pairs)
        rules = {k: criteria(v["parallel_vs_teacher"], v["parallel_vs_serial"]) for k, v in panels.items()}
        save(a.output/"result.json", dict(plan_sha256=a.sha256, panels=panels, coverage=coverage, files=files,
             vocal_tails=tails, criteria=rules, qualifies=all(all(v.values()) for v in rules.values())))
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES") != p["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("The registered catalogue GPU is unavailable")
    configure(p["seed"], "cuda")
    if runtime("cuda") != p["training_runtime"]:
        raise ValueError("Changed assessment runtime")
    device = torch.device("cuda:0")
    peers = fader_null.peer_models(systems(p, "cuda"))
    gain = teacher_gain(p, device)
    donor = shrink.source(old, peers)
    ref = old["shrinkage"]
    knots = model.load_settings(old, ref["checkpoint"], ref["checkpoint_sha256"], device)
    def evaluate(mix, truth, start):
        return screen.measure(peers, mix, truth, start, device, donor, gain, knots)
    catalog.score_panel(p, a.sha256, a.output, a.panel, device, evaluate)


if __name__ == "__main__":
    main()
