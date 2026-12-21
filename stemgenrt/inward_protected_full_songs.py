"""Confirm physically protected backward-pass stems over nine complete performances per recording."""
import argparse
from collections import Counter, defaultdict
import hashlib
import os
from pathlib import Path

import numpy as np
import torch

from . import reverse_context_fusion as fusion
from . import reverse_context_fusion_training as direction,solo_mute_protection as protected,inward_protection_evaluation as pilot, inward_protection as inward
from .reverse_context_fusion_playback import load_weights as read_weights
from . import drum_conditioned_training as studio
from . import rate_shift_ensemble
from . import solo_routing_catalogues as catalog
from .joint_residual_training import check_track
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, save, sha

SCHEMA = "inward-protected-complete-songs-v1"
PANELS = ("studio", "commercial", "external")
BLOCK = 32768
ARMS = ("original","released","raw","legacy","inward")


def load_weights(plan):
    ref=plan["reverse_endpoint"]
    return torch.from_numpy(read_weights(ref["path"],ref["sha256"],ref["plan_sha256"],"reverse")).to("cuda")


def material(p, label, item, renderer):
    if label == "studio":
        track = renderer.tracks[item["id"]]
        check_track(track, item)
        return studio.recording(track)
    return catalog.material(item, p["assessments"][label]["format"])


def physical(media, kind):
    """Return the complete dry input and per-source truth for one physical intervention."""
    if kind == "natural":
        return media["mixture"], [media[k] for k in pilot.ROLES]
    role, mode = kind.split("_")
    if mode == "solo":
        return media[role], [media[k] if k == role else None for k in pilot.ROLES]
    if mode == "absent":
        return media["mixture"] - media[role], [None if k == role else media[k] for k in pilot.ROLES]
    raise ValueError("Unknown physical intervention")


def members(wave,render):
    single=[]
    def capture(x):
        y=render(x)
        if not single:single.append(y)
        return y
    released,extra=fusion.passes(wave,capture,("reverse",))
    return single[0],released,extra["reverse"]


def slices(mix,single,released,fourth,weights):
    if weights.device.type!="cuda":
        raise ValueError("Complete protected audio requires its registered CUDA device")
    for at in range(0,mix.shape[-1],BLOCK):
        end=min(mix.shape[-1],at+BLOCK);left=max(0,at-fusion.HALF);right=min(mix.shape[-1],end+fusion.HALF)
        first,last=at-left,end-left
        base=torch.from_numpy(released[...,left:right]).to("cuda");m=torch.from_numpy(mix[...,left:right]).to("cuda")
        extra=torch.from_numpy(fourth[...,left:right]).to("cuda")
        raw=direction.estimate(m,base,direction.bands(base,extra,first,last),weights,first,last)
        dry = m[..., first:last]
        baseline = base[..., first:last]
        stable, inward_proof = inward.protect(dry, baseline, raw)
        legacy, legacy_proof = protected.protect(dry, baseline, raw)
        ys = {"original": torch.from_numpy(single[...,at:end]).to("cuda"), "released":baseline,
              "raw":raw, "inward":stable, "legacy":legacy}
        if any(not torch.isfinite(v).all() or not torch.equal(v[3],dry-((v[0]+v[1])+v[2])) for v in ys.values()):
            raise ArithmeticError("Invalid protected whole-track reconstruction")
        yield at, end, ys, {"certificate":inward_proof, "legacy_certificate":legacy_proof}


def audio_digest():
    return {arm: [[hashlib.sha256(), hashlib.sha256()] for _ in pilot.ROLES] for arm in ARMS}


@torch.inference_mode()
def measure(wave, refs, render, weights, *, native=None):
    dry = rate_shift_ensemble.checked_mix(wave.numpy())
    single,released,fourth=members(dry,render)
    energy = torch.zeros((), device="cuda", dtype=torch.float64)
    power = torch.zeros(4, device="cuda", dtype=torch.float64)
    errors = {name: torch.zeros_like(power) for name in ARMS}
    hashes = audio_digest()
    outside = {name: 0 for name in errors}
    peaks = {name: 0. for name in errors}
    certificates = {key: dict(changed_blocks=0,blocks=0,source_inequalities=0,violations=0)
                    for key in ("certificate","legacy_certificate")}
    for start, end, estimates, check in slices(dry,single,released,fourth,weights):
        for key, totals in certificates.items():
            for k in totals:
                totals[k] += check[key][k]
        part = slice(start, end)
        mix = wave[:, part].to("cuda", torch.float64)
        truth = torch.stack([torch.zeros_like(mix) if ref is None else ref[:, part].to("cuda", torch.float64) for ref in refs])
        energy += mix.square().sum()
        power += truth.square().sum((-1, -2))
        if native is not None:
            reference = {k:v[...,part] for k,v in native.items()}
        for a, y in estimates.items():
            errors[a] += (truth - y.double()).square().sum((-1, -2))
            cpu = y.cpu().numpy()
            for stem, channels in enumerate(hashes[a]):
                for ch, digest in enumerate(channels):
                    digest.update(np.ascontiguousarray(cpu[stem, ch]))
            if native is not None:
                v = reference[a]
                if not np.array_equal(v[3], dry[:, part] - ((v[0] + v[1]) + v[2])):
                    raise ArithmeticError("Native residual does not close")
                delta = np.abs(cpu.astype(np.float64) - v)
                outside[a] += int((delta > 2e-5 + 2e-4*np.abs(cpu.astype(np.float64))).sum())
                peaks[a] = max(peaks[a], float(delta.max()))
    stats = dict(frames=dry.shape[1], mix_energy=energy.item(), target_energy=power.tolist(),
                 errors={k: v.tolist() for k,v in errors.items()},
                 hashes={k: [[d.hexdigest() for d in c] for c in h] for k,h in hashes.items()}, exact_residual=True,**certificates)
    if native is not None:
        return stats, dict(outside=outside, maximum=peaks, scalars_per_arm=8*dry.shape[1])
    return stats


def report(p, digest, out):
    files, panels, coverage, criteria = {}, {}, {}, {}
    for label in PANELS:
        spec = p["assessments"][label]
        docs = []
        for i, item in enumerate(spec["songs"]):
            f = out / label / f"{i:03}.json"
            doc = read(f)
            if (doc["item"] != item or doc["plan_sha256"] != digest or doc["endpoint_sha256"] != p["reverse_endpoint"]["sha256"]
                    or set(doc["views"]) != set(pilot.KINDS) or not all(v["exact_residual"] for v in doc["views"].values())):
                raise ValueError("Incomplete registered whole-song evidence")
            docs.append(doc)
            files[label + "/" + f.name] = sha(f)
        wrapped=[{"item":row["item"],"cuts":[{"views":row["views"]}]} for row in docs]
        tables,totals=pilot.table(wrapped,p["seed"],spec["equal_corpus_weight"])
        short = pilot.fine.certificate_counts(wrapped, "legacy_certificate")
        criteria[label]=pilot.requirements(tables,totals,short)
        panels[label]=tables
        coverage[label]=dict(artists=len(docs),groups=dict(Counter(row["item"]["root"] for row in docs)),
                             frames=sum(row["views"]["natural"]["frames"] for row in docs),physical_views=len(docs)*9,certificates=totals,legacy_certificates=short)
    save(out / "result.json", dict(plan_sha256=digest, fitted_endpoint_sha256=p["reverse_endpoint"]["sha256"], files=files,
         selected=p["selected"], panels=panels, coverage=coverage, criteria=criteria, qualifies=all(all(c.values()) for c in criteria.values()), optimizer_updates=0))


def score_recording(p, panel, i, item, digest, out, renderer, weights):
    folder = out/panel
    folder.mkdir(exist_ok=True)
    f = folder / f"{i:03}.json"
    identity = dict(item=item, plan_sha256=digest, endpoint_sha256=p["reverse_endpoint"]["sha256"], device="cuda:0")
    partial = out/"partial"/panel/(f.stem+".json")
    if f.is_file():
        completed = read(f)
        if any(completed[k] != v for k,v in identity.items()) or set(completed["views"]) != set(pilot.KINDS):
            raise ValueError("Changed recovered complete recording")
        if partial.is_file():
            last = read(partial)
            if any(completed[k] != v for k,v in last.items()):
                raise ValueError("Partial recording conflicts with its completed result")
            partial.unlink()
        return False
    views = {}
    if partial.is_file():
        recovered = read(partial)
        if any(recovered[k] != v for k,v in identity.items()) or not set(recovered["views"]) <= set(pilot.KINDS):
            raise ValueError("Changed recovered intervention")
        views = recovered["views"]
    partial.parent.mkdir(parents=True,exist_ok=True)
    data = material(p, panel, item, renderer)
    for kind in pilot.KINDS:
        allowed(p)
        if kind in views:
            continue
        wave, truth = physical(data, kind)
        views[kind] = measure(wave, truth, renderer.render, weights)
        save(partial, identity | dict(views=views))
        del wave, truth
    save(f, identity | dict(views=views))
    partial.unlink()
    del data
    return True


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("score", "report"))
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--panel", choices=PANELS)
    a = cli.parse_args()
    p = read(a.plan)
    if (sha(a.plan) != a.sha256 or p["schema"] != SCHEMA or p["selected"]!="inward" or p["optimizer_updates"] != 0
            or (a.stage == "score") != bool(a.panel) or any(sha(f) != h for f,h in (p["source_bindings"] | p["input_bindings"]).items())):
        raise ValueError("Changed full-song directional assessment")
    allowed(p)
    if a.stage == "report":
        report(p, a.sha256, a.output)
        return
    if os.environ["CUDA_VISIBLE_DEVICES"] != p["gpu_uuid"] or torch.cuda.device_count() != 1 or not torch.cuda.is_available():
        raise RuntimeError("Registered GPU unavailable")
    configure(p["seed"], "cuda")
    if runtime("cuda") != p["training_runtime"]:
        raise RuntimeError("Changed registered GPU")
    renderer = direction.Renderer(p)
    weights = load_weights(p)
    for i, item in enumerate(p["assessments"][a.panel]["songs"]):
        if score_recording(p,a.panel,i,item,a.sha256,a.output,renderer,weights):
            print(a.panel,i+1,item["artist"],flush=True)


if __name__ == "__main__":
    main()
