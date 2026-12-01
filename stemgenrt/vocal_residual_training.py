"""Reconstruct, export and score the matched full-network vocal training endpoints."""
import argparse
from pathlib import Path
import re

import numpy as np
import torch

from . import checkpoint, vocal_continuation_training as scoring, vocal_mask_training
from .banded import BandSeparator
from .joint_teacher_training import configure
from .peer_readout_training import allowed, read, record_lock, save, sha

SCHEMA = "matched-vocal-physical-other-v1"
ARMS = ("physical", "reference")
PANELS = ("anchor", "primary")
CONTRASTS = (("midpoint", "filtered"), ("reference", "filtered"), ("physical", "filtered"),
             ("reference", "midpoint"), ("physical", "midpoint"), ("physical", "reference"),
             ("physical", "release"))
START, STEPS, BATCH = 9280000, 2048, 16
PEERS = {"drums": "923701361e50db8418e1b9e17f5b3f1728857e1707024ca1c3820d459f708cf6",
         "bass": "8a833d76f69a937943267ab500b13702a5151fcc5afd46bee84e66c6c2d9efd7"}


def restore_endpoint_with_config(parent, endpoints, peers, path, digest, arm):
    """Restore the final EMA and validate its initialization, peer identities and training schedule."""
    if (arm not in ARMS or type(parent) is not BandSeparator or parent.sources != ("vocals",)
            or peers != PEERS or not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest)):
        raise ValueError("Require the registered vocal midpoint, inference peers, arm and checkpoint digest")
    base = checkpoint.state_sha256(parent.state_dict())
    state = checkpoint.load_training_checkpoint(path, sha256=digest, device="cpu", restore_rng=False)
    cfg, provenance = state.config, state.model.provenance
    expected = {"model_family": "banded", "target_source": "vocals", "precision": "fp32", "steps": STEPS,
                "batch_size": BATCH, "data_start": START, "lr": 6e-5, "min_lr": 6e-6, "warmup": 80,
                "crop_samples": 264576, "warmup_samples": 88064, "ema_decay": .995, "vocal_midpoint_sha256": base}
    physical = arm == "physical"
    if (any(cfg.get(k) != v for k,v in expected.items()) or state.step != STEPS or state.ema.updates != STEPS
            or state.ema.decay != .995 or state.ema.base_state_sha256 != base
            or state.next_sample_index != START + BATCH * STEPS or cfg.get("auxiliary_weight", .1) != .1
            or cfg.get("extra_ordinary_primary_sdr_weight", 0.) != (0. if physical else .2)
            or cfg.get("residual_other_sdr_weight", 0.) != (.2 if physical else 0.)
            or cfg.get("residual_other_weight", 0.) != 0. or cfg.get("residual_peer_sha256") != (peers if physical else None)
            or provenance.get("current_stage_vocal_midpoint") != {"state_sha256": base, "endpoints": endpoints}
            or parent.provenance["training_updates"] != 48000 or provenance["parent_training_updates"] != 48000
            or provenance["training_updates"] != 48000 + STEPS or state.model.architecture_metadata != parent.architecture_metadata):
        raise ValueError("Incomplete or mismatched vocal residual training endpoint")
    model = state.ema.inference_copy(state.model).eval().requires_grad_(False)
    fixed = dict(parent.named_buffers())
    trained = dict(model.named_buffers())
    if fixed.keys() != trained.keys() or any(not torch.equal(value.cpu(), trained[k].cpu()) for k,value in fixed.items()):
        raise ValueError("Vocal training changed a fixed inference buffer")
    identity = {"arm": arm, "checkpoint_sha256": digest, "state_sha256": checkpoint.state_sha256(model.state_dict()),
                "midpoint_state_sha256": base, "matched_parents": endpoints, "peers": peers, "updates": state.step,
                "parent_updates": 48000, "data_range": [START, state.next_sample_index], "data_identity": state.data_identity}
    return model, identity, cfg


def load_endpoint(parent, endpoints, peers, path, digest, arm):
    model, identity, _ = restore_endpoint_with_config(parent, endpoints, peers, path, digest, arm)
    return model, identity


def score(p, digest, out, device, panel, indices=None):
    receipt = out / "endpoint.json"
    seal, endpoint_hash = read(receipt), sha(receipt)
    if seal["plan_sha256"] != digest:
        raise ValueError("The vocal checkpoint receipt belongs to another plan")
    streams, ids, peers = vocal_mask_training.systems(p, device)
    voices = streams[-1]
    for arm in ARMS:
        ref = seal["checkpoints"][arm]
        model, identity = load_endpoint(voices["midpoint"], ids, peers, ref["path"], ref["sha256"], arm)
        if identity != seal["arms"][arm]:
            raise ValueError("The restored vocal EMA differs from the sealed endpoint")
        voices[arm] = model.to(device)
    for name in ("original", "repeat"):
        del voices[name]
    folder = out / panel / device
    folder.mkdir(parents=True, exist_ok=True)
    seen = set()
    for i,item in enumerate(p[panel]):
        if indices is not None and i not in indices:
            continue
        allowed(p)
        f = folder / f"{i:03d}.json"
        key = dict(item, device=device, plan_sha256=digest, endpoint_sha256=endpoint_hash)
        with record_lock(f.with_suffix(".lock")):
            if f.exists():
                if any(read(f).get(k) != v for k,v in key.items()):
                    raise ValueError("A recovered vocal observation has different inputs")
            else:
                track = streams[0][item["id"]]
                scoring.check_track(track, item)
                save(f, key | scoring.measure(p, track, item, streams, seen, device))
        print(panel, device, i+1, item["artist"], flush=True)


def report(p, digest, out, device):
    endpoint_hash = sha(out/"endpoint.json")
    panels, files = {}, {}
    for panel in PANELS:
        active = []
        for i,item in enumerate(p[panel]):
            f = out/panel/device/f"{i:03d}.json"
            row = read(f)
            if (any(row.get(k) != v for k,v in item.items()) or row["plan_sha256"] != digest
                    or row["endpoint_sha256"] != endpoint_hash or row["device"] != device):
                raise ValueError("Saved artist measurement differs from its registration")
            files[panel+"/"+f.name] = sha(f)
            if min(row["active"]) > 0:
                active.append(row)
        groups = {k: np.flatnonzero([r["root"] == k for r in active]) for k in sorted({r["root"] for r in p[panel]})}
        checks = {"coverage": len(groups) == 2 and min(map(len, groups.values())) >= 8}
        effects, objective = {}, False
        if len(groups) == 2 and all(len(ix) for ix in groups.values()):
            rng = np.random.default_rng(p["seed"])
            draw = np.concatenate([rng.choice(ix, (20000, len(ix))) for ix in groups.values()], axis=1)
            for arm,base in CONTRASTS:
                x = np.stack([scoring.delta(row, arm, base) for row in active])
                fields = np.c_[x[:, :2], x[:, :2].mean(1)]
                effects[arm+"_minus_"+base] = {"mean_db": x.mean(0).tolist(), "median_db": np.median(x,0).tolist(),
                    "intervals_vocals_other_joint": np.quantile(fields[draw].mean(1), [.025,.975], axis=0).tolist(),
                    "by_corpus": {k: x[ix].mean(0).tolist() for k,ix in groups.items()}}
            released, parent, matched = [effects["physical_minus_"+k] for k in ("filtered", "midpoint", "reference")]
            a, b, c = [entry["mean_db"] for entry in (released, parent, matched)]
            checks.update(positive_vs_filtered=min(a[:2]) > 0, positive_other_vs_midpoint=b[1] > 0,
                          quiet=min(a[2], b[2]) >= -.05, isolated=min(a[3], b[3]) >= -.10,
                          absent=max(a[4], b[4]) <= .25, bass_exact=all(v == 0 for v in a[5:7]+b[5:7]),
                          boundaries=max(a[7:]+b[7:]) <= .10)
            if panel == "primary":
                checks.update(vocals=a[0] >= .04, other=a[1] >= .03,
                    positive_intervals=min(released["intervals_vocals_other_joint"][0][1:]) > 0,
                    positive_corpora=all(sum(v[:2]) > 0 for v in released["by_corpus"].values()))
            objective = c[1] >= .02 and c[0] >= -.02 and min(matched["intervals_vocals_other_joint"][0][1:]) > 0
        panels[panel] = {"active": len(active), "counts": {k: len(ix) for k,ix in groups.items()}, "effects": effects,
                         "checks": checks, "residual_objective_advantage": bool(objective)}
    result = {"plan_sha256": digest, "endpoint_sha256": endpoint_hash, "device": device, "metrics": scoring.METRICS,
              "artist_files": files, "panels": panels,
              "eligible_for_development": all(all(r["checks"].values()) for r in panels.values())}
    save(out/("result-"+device+".json"), result)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("score","report"))
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--sha256", required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", choices=("cuda","cpu"), default="cpu")
    args = ap.parse_args()
    p = read(args.plan)
    if (sha(args.plan) != args.sha256 or p["schema"] != SCHEMA
            or {r["artist"] for r in p["anchor"]} & {r["artist"] for r in p["primary"]}
            or any(len(set(r["artist"] for r in p[g])) != len(p[g]) for g in PANELS)
            or any(sha(f) != h for f,h in (p["source_bindings"] | p["input_bindings"]).items())):
        raise ValueError("Invalid vocal residual training plan, source or artist panel")
    allowed(p)
    configure(p["seed"], args.device if args.stage == "score" else "cpu")
    with record_lock(args.output/"run.lock"):
        if args.stage == "report":
            report(p, args.sha256, args.output, args.device)
        else:
            for panel in PANELS:
                score(p, args.sha256, args.output, args.device, panel)
