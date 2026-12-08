"""Evaluate guided and unguided inputs to the same trained parallel vocal expert."""
import argparse
import os
from pathlib import Path

import torch

from . import fader_null, instrument_vocal_training as scoring, vocal_guide_cancellation as model, parallel_residual_vocals as early
from . import stereo_wiener_training as study, vocal_correction_shrinkage as shrink
from .bandwise_drum_blend import teacher_gain
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, save, sha
from .vocal_symmetry_training import systems


def measure(peers, mix, truth, start, device, donor, bass_gain, knots):
    leaves, outputs, cert = model.signals(peers, mix, device, bass_gain, donor, knots, (*model.ARMS,model.BASE))
    rows = scoring.score_signals(leaves, mix, truth, start, device, vocal_outputs=outputs)
    for i, row in enumerate(rows):
        row.update(bounds={k: v[i].tolist() for k, v in cert.items()}, verified_hops=(mix.shape[-1]+127)//128)
    return rows


def criteria(panels, arm):
    t = panels["transfer"][arm+"_vs_"+model.BASE]
    dev = panels["development"][arm+"_vs_"+model.BASE]["four_stems"]["mean"]
    def reaches(table, key, threshold):
        value = table[key]["mean"]
        return value is not None and value >= threshold
    checks = dict(other=reaches(t,"other",.008), vocals=reaches(t,"vocals",.003),
                  four=reaches(t,"four_stems",.005) and t["four_stems"]["ci975"][0]>0,
                  development=dev is not None and dev>=0, interventions=all(reaches(t,k,-.05) for k in study.KINDS[1:]),
                  frozen_stems=all(t[k]["mean"]==0 for k in ("drums","bass")))
    if arm=="guide_response":
        matched = panels["transfer"]["guide_response_vs_direct_guide"]
        checks["extra_call"] = reaches(matched,"four_stems",.001) and reaches(matched,"vocals",-.003)
    return checks


def report(p,digest,out):
    arms=(*model.ARMS,model.BASE)
    pairs=[(a,b) for a in arms for b in ("teacher","parent")]
    pairs += [(a,model.BASE) for a in model.ARMS]+[("guide_response","direct_guide"),("teacher","parent")]
    panels,files,coverage,cert=study.summarize_results(p,digest,out,arms,pairs)
    tests={a:criteria(panels,a)|{"per_hop_bounds": all(v["hops_per_arm"]>0 for v in cert.values())} for a in model.ARMS}
    qualified={k:all(v.values()) for k,v in tests.items()}
    save(out/"result.json",dict(plan_sha256=digest,endpoint_sha256=sha(out/"endpoint.json"),panels=panels,files=files,
         coverage=coverage,certificates=cert,criteria=tests,qualified_arms=qualified,qualifies=any(qualified.values()),
         optimizer_updates=0,score_device="cuda:0"))
    print("Guided vocal comparison",qualified,flush=True)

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
    old = model.previous(p)
    knots = early.load_settings(old, ref["checkpoint"], ref["checkpoint_sha256"], "cuda")
    ep = a.output/"endpoint.json"
    endpoint = dict(plan_sha256=a.sha256, score_device="cuda:0", optimizer_updates=0, source=p["projected_reference"],
                    calibrated_source=ref, knots=knots.tolist(), arms=list(model.ARMS), guide_gain=p["guide_gain"], graphs=p["parallel_graphs"])
    if a.stage == "prepare":
        if ep.exists() and read(ep) != endpoint:
            raise ValueError("Different frozen parallel vocal endpoint")
        save(ep, endpoint)
        return
    if read(ep) != endpoint:
        raise ValueError("The original calibrated caller changed before scoring")
    children = systems(p, "cuda")
    peers = fader_null.peer_models(children)
    donor = shrink.source(old, peers)
    device = next(peers.parameters()).device
    scoring.score_panel(p, a.sha256, a.output, children, a.panel, device,
                        lambda m, t, s: measure(peers, m, t, s, device, donor, p["teacher_gain"], knots),
                        interventions=study.views, kinds=study.KINDS)


if __name__ == "__main__":
    main()
