"""Artist-paired transfer of sealed native three-stem heads on known training corpora."""
import math

import numpy as np
import torch
from torch import nn

from . import bass_agreement_training as aligned, checkpoint, joint_residual_heads as joint
from .joint_residual_training import check_track, read_audio
from .joint_teacher_training import RECIPE, load_endpoint
from .mask_teacher_training import render
from .peer_readout_training import allowed, read, save, sha

ROLES = ("release", "parent", *RECIPE.arms)
METRICS = ("Bass", "physical Other", "quiet Bass", "quiet Other", "isolated Bass", "absent Bass level", "Drums", "Vocals")


@torch.inference_mode()
def measure(p, item, track, models, seen, device):
    warm = p["warmup_samples"]
    error = torch.zeros(len(ROLES), len(METRICS), device=device, dtype=torch.float64)
    signal = torch.zeros_like(error[0])
    boundary = torch.zeros_like(error[:, :2])
    high = torch.zeros_like(boundary)
    active = torch.zeros(4, device=device, dtype=torch.int64)
    taper = torch.hann_window(2048, device=device, dtype=torch.float64)
    for offset in item["offsets"]:
        allowed(p)
        media = read_audio(track, offset, p, seen)
        m, b, o, d, v = (media[k].to(device) for k in ("mixture", "bass", "other", "drums", "vocals"))
        absent = m - b
        audio = torch.stack((m, b + .25 * absent, b, absent))
        mix = audio[..., warm:]
        truth = torch.stack((b, o, b, .25 * o, b, torch.zeros_like(b), d, v))[..., warm:].double()
        energy = truth.square().sum((1, 2))
        energy[5] = mix[3].double().square().sum()
        signal += energy
        activity = truth[[0, 1, 6, 7], :, :176400].reshape(4, 2, 4, 44100).square().mean((1, 3))
        active += (activity >= 1e-5).sum(1)
        for n, model in enumerate(models):
            drums, vocals = (render(model[s], audio[:2], warm) for s in ("drums", "vocals"))
            bass = render(model["bass"], audio, warm)
            six = aligned.predictions(bass, mix, drums, vocals)
            for k in (0, 1):
                if not torch.equal(six[2*k + 1], mix[k] - ((drums[k] + bass[k]) + vocals[k])):
                    raise ValueError("The streaming residual lost physical alignment")
            delta = torch.cat((six, drums[:1], vocals[:1])).double() - truth
            error[n] += delta.square().sum((1, 2))
            boundary[n] += (delta[:2, :, 128::128] - delta[:2, :, 127:-1:128]).square().sum((1, 2))
            spec = torch.fft.rfft(delta[:2].unfold(-1, 2048, 1024) * taper)
            high[n] += spec[..., math.ceil(4000 * 2048 / 44100):].abs().square().sum((1, 2, 3))
    return {k: v.tolist() for k, v in {"error": error, "signal": signal, "boundary": boundary,
                                         "high_frequency": high, "active": active}.items()}


def score(p, digest, out, device, tracks, release, parents, indexes=None):
    seal = read(out / "endpoint.json")
    path = out / "paired.pt"
    if seal["plan_sha256"] != digest or seal["steps"] != len(p["schedule"]) or sha(path) != seal["paired_sha256"]:
        raise ValueError("A complete frozen optimizer endpoint is required")
    models = [nn.ModuleDict({s: release[s] for s in joint.STEMS}), parents]
    for arm in RECIPE.arms:
        model = load_endpoint(parents, path, seal["paired_sha256"], arm)
        if {s: checkpoint.state_sha256(model[s].state_dict()) for s in joint.STEMS} != seal["states"][arm]:
            raise ValueError("Trained endpoint states differ")
        models.append(model)
    target = out / device
    target.mkdir(exist_ok=True)
    seen = set()
    for i, item in enumerate(p["transfer"]):
        if indexes is not None and i not in indexes:
            continue
        allowed(p)
        track = tracks[item["id"]]
        check_track(track, item)
        f = target / f"{i:03d}.json"
        identity = dict(item, device=device, plan_sha256=digest, paired_sha256=seal["paired_sha256"])
        if f.exists():
            row = read(f)
            if any(row.get(k) != v for k, v in identity.items()):
                raise ValueError("Saved transfer record has a different identity")
        else:
            save(f, identity | measure(p, item, track, models, seen, device))
        print(device, i + 1, track.name, flush=True)


def differences(row, arm, baseline):
    a, b = ROLES.index(arm), ROLES.index(baseline)
    e, signal = np.array(row["error"]), np.array(row["signal"])
    sdr = np.clip(10 * np.log10((signal + 1e-12) / (e + 1e-12)), -60, 60)
    change = sdr[a] - sdr[b]
    change[5] = 10 * np.log10((e[a, 5] + 1e-12) / (e[b, 5] + 1e-12))
    return np.concatenate((change, *(10 * np.log10((np.array(row[k])[a] + 1e-12) / (np.array(row[k])[b] + 1e-12))
                                    for k in ("boundary", "high_frequency"))))


def report(p, digest, out, device):
    seal = read(out / "endpoint.json")
    if seal["plan_sha256"] != digest or seal["paired_sha256"] != sha(out / "paired.pt"):
        raise ValueError("The trained checkpoint changed before reporting")
    rows, files = [], {}
    for i, item in enumerate(p["transfer"]):
        f = out / device / f"{i:03d}.json"
        row = read(f)
        identity = dict(item, plan_sha256=digest, device=device, paired_sha256=seal["paired_sha256"])
        if any(row.get(k) != v for k, v in identity.items()):
            raise ValueError("Scored artist differs from the plan")
        rows.append(row)
        files[f.name] = sha(f)
    active = [r for r in rows if min(r["active"][:2]) > 0]
    roots = sorted({r["root"] for r in rows})
    strata = {k: np.flatnonzero([r["root"] == k for r in active]) for k in roots}
    coverage = len(strata) == 2 and all(len(ix) >= 8 for ix in strata.values())
    effects = {}
    checks = {"coverage": coverage}
    if len(strata) == 2 and all(len(ix) for ix in strata.values()):
        rng = np.random.default_rng(p["seed"])
        draws = np.concatenate([rng.choice(ix, (20000, len(ix))) for ix in strata.values()], axis=1)
        for arm, baseline in (("distilled", "reference"), ("distilled", "parent"), ("distilled", "release"), ("reference", "parent")):
            delta = np.stack([differences(row, arm, baseline) for row in active])
            joint_db = delta[:, :2].mean(1)
            peers = {}
            for j, stem in enumerate(("drums", "vocals")):
                selected = [r for r in rows if r["active"][2+j] > 0]
                peers[stem] = {"mean_db": float(np.mean([differences(r, arm, baseline)[6+j] for r in selected])) if selected else None,
                               "counts": {k: sum(r["root"] == k for r in selected) for k in roots}}
            effects[arm + "_minus_" + baseline] = {
                "mean_db": delta.mean(0).tolist(), "joint_mean_db": float(joint_db.mean()),
                "joint_ci95": np.percentile(joint_db[draws].mean(1), [2.5, 97.5]).tolist(),
                "by_corpus": {k: delta[ix].mean(0).tolist() for k, ix in strata.items()}, "active_peers": peers}
        matched = effects["distilled_minus_reference"]
        parent = effects["distilled_minus_parent"]
        release = effects["distilled_minus_release"]
        m = parent["mean_db"]
        checks.update(matched_joint=matched["joint_mean_db"] >= .05 and matched["joint_ci95"][0] > 0,
                      matched_stems=min(matched["mean_db"][:2]) > 0,
                      matched_corpora=all(sum(a[:2]) > 0 for a in matched["by_corpus"].values()),
                      parent_stems=min(m[:2]) >= .05, parent_joint=parent["joint_ci95"][0] > 0,
                      parent_quiet_solo=min(m[2:5]) >= -.10, parent_absent=m[5] <= .25,
                      release_stems=min(release["mean_db"][:2]) >= .05,
                      parent_boundary=max(m[8:10]) <= .25, parent_high_frequency=max(m[10:]) <= .10,
                      peers=all(min(s["counts"].values()) >= 5 and s["mean_db"] >= -.10
                                for e in (matched, parent) for s in e["active_peers"].values()))
    result = {"plan_sha256": digest, "paired_sha256": seal["paired_sha256"], "device": device, "steps_per_arm": seal["steps"],
              "active_artists": len(active), "per_corpus": {k: len(ix) for k, ix in strata.items()}, "artist_files": files,
              "metrics": [*METRICS, "Bass boundary error", "Other boundary error", "Bass HF error", "Other HF error"],
              "effects": effects, "checks": checks, "eligible_for_development": all(checks.values())}
    save(out / device / "result.json", result)
    return result
