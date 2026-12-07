"""Fit a vocal-only residual correction under artist-level isolated and muted voice constraints."""
import argparse
import os
from pathlib import Path

import torch

from . import checkpoint, fader_null, instrument_vocal_training as scoring, residual_vocal as model
from .bandwise_drum_blend import teacher_gain
from .instrument_conditioned_vocals import KINDS
from .joint_residual_training import check_track, read_audio
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, record_lock, save, sha
from .vocal_symmetry_training import systems


def measure(peers, mix, truth, start, device, gain, weights=None):
    arms = model.ARMS if weights is None else tuple(weights)
    signals = model.signals(peers, mix, device, gain, arms)
    return scoring.score_signals(signals, mix, truth, start, device, weights)


def artist_curves(doc, arm, grid):
    curves = {}
    device = grid.device
    tensor = lambda values: torch.tensor(values, device=device, dtype=torch.float64)
    for kind in KINDS[:3]:
        rows = [r for r in doc["rows"] if r["kind"] == kind]
        if len(rows) != (8 if kind == "ordinary" else 2):
            raise ValueError("Incomplete vocal calibration artist")
        if kind != "ordinary":
            rows = [r for r in rows if r["mix_energy"] > 2e-5 * r["frames"]]
        if not rows:
            continue
        signals = tensor([r["signal"] for r in rows]).sum(0)
        errors = tensor([r["errors"]["teacher"] for r in rows]).sum(0)
        sq, cross_voice, cross_other = tensor([r["moments"][arm] for r in rows]).sum(0)
        for source, index, cross in (("vocals", 2, cross_voice), ("other", 3, -cross_other)):
            if kind != "ordinary" and index == 3:
                continue
            if kind == "ordinary" and signals[index] <= 2e-5 * sum(r["frames"] for r in rows):
                continue
            baseline = errors[index]
            after = baseline + (2 * cross + grid * sq) * grid
            metric = source if kind == "ordinary" else kind
            curves[metric] = 10 * torch.log10(baseline.clamp_min(1e-24) / after.clamp_min(1e-24))
    return curves


def lower_decile(groups):
    # Every corpus has the same mass, divided among its eligible artists.
    data = torch.cat(groups)
    masses = torch.cat([g.new_full((len(g),), 1 / (len(groups) * len(g))) for g in groups])
    values, order = torch.sort(data, dim=0, stable=True)
    weights = masses[order]
    centers = weights.cumsum(0) - .5 * weights
    upper = (centers < .10).sum(0).clamp(max=len(data) - 1)
    lower = (upper - 1).clamp_min(0)
    columns = torch.arange(data.shape[1], device=data.device)
    lo, hi = centers[lower, columns], centers[upper, columns]
    fraction = ((.10 - lo) / (hi - lo).clamp_min(1e-15)).clamp(0, 1)
    return torch.lerp(values[lower, columns], values[upper, columns], fraction)


def fit_grid(docs, arm, device):
    if torch.device(device).type != "cuda":
        raise ValueError("Fit vocal residual gains on CUDA")
    grid = torch.arange(21, device=device, dtype=torch.float64) / 20
    rows = [(v["item"]["root"], artist_curves(v, arm, grid)) for v in docs]
    roots = sorted({r for r, _ in rows})
    curves, counts = {}, {}
    for key in ("vocals", "other", "vocal_solo", "vocal_absent"):
        groups = [[v[key] for r, v in rows if r == root and key in v] for root in roots]
        counts[key] = dict(zip(roots, map(len, groups), strict=True))
        if not all(groups):
            raise ValueError("Missing eligible vocal calibration corpus for " + key)
        stacked = [torch.stack(g) for g in groups]
        curves[key] = torch.stack([g.mean(0) for g in stacked]).mean(0)
        if key in KINDS[1:3]:
            curves[key + "_p10"] = lower_decile(stacked)
    feasible = torch.ones_like(grid, dtype=torch.bool)
    for key in KINDS[1:3]:
        feasible &= (curves[key] >= -.05) & (curves[key + "_p10"] >= -.50)
    objective = .5 * (curves["vocals"] + curves["other"])
    if not feasible[0] or not all(torch.isfinite(x).all() for x in curves.values()):
        raise ArithmeticError("Invalid held-intervention calibration curve")
    index = torch.argmax(objective.masked_fill(~feasible, -torch.inf))
    return grid[index].cpu(), dict(grid=grid.tolist(), feasible=feasible.tolist(), objective=objective.tolist(),
                                    curves={k: v.tolist() for k, v in curves.items()}, artists=counts)


def collect_fit(p, digest, out, children, replay, device, evaluate):
    folder = out / "artists"
    folder.mkdir(exist_ok=True)
    docs, files, seen = [], {}, set()
    for i, item in enumerate(p["fit"]):
        allowed(p)
        track = children[0][item["id"]]
        check_track(track, item)
        f = folder / f"{i:03}.json"
        if not f.exists():
            if replay:
                raise ValueError("Missing vocal calibration evidence")
            rows = []
            for j, passage in enumerate(item["passages"]):
                allowed(p)
                offset = passage["offset"]
                guards = j in (0, len(item["passages"]) - 1)
                mix, refs = scoring.views(read_audio(track, offset, p, seen), guards)
                kinds = KINDS[:3] if guards else KINDS[:1]
                values = evaluate(mix[:len(kinds)], {k: v[:len(kinds)] for k, v in refs.items()}, p["warmup_samples"])
                rows.extend(dict(kind=k, offset=offset, **v) for k, v in zip(kinds, values, strict=True))
            save(f, dict(item=item, plan_sha256=digest, device=str(device), rows=rows))
        doc = read(f)
        if doc["item"] != item or doc["plan_sha256"] != digest or doc["device"] != str(device):
            raise ValueError("Changed vocal calibration observations")
        docs.append(doc)
        files[f.name] = sha(f)
        print("Fit artist", i + 1, item["artist"], flush=True)
    return docs, files


def fit(p, digest, out, children, replay):
    peers = fader_null.peer_models(children)
    device = next(peers.parameters()).device
    if device.type != "cuda":
        raise RuntimeError("Registered CUDA device required")
    gain = teacher_gain(p, device)
    docs, files = collect_fit(p, digest, out, children, replay, device,
                              lambda m, r, s: measure(peers, m, r, s, device, gain))
    allowed(p)
    weights, diagnostics = {}, {}
    for a in model.ARMS:
        weights[a], diagnostics[a] = fit_grid(docs, a, device)
    weights[model.CONTROL] = model.frozen_gain(p, device).cpu()
    state = checkpoint.state_sha256(weights)
    path = out / "vocals.pt"
    if path.exists() or replay:
        previous = torch.load(path, map_location="cpu", weights_only=True)
        if previous["state_sha256"] != state or previous["files"] != files or previous["plan_sha256"] != digest:
            raise ValueError("Recovered vocal checkpoint differs")
        model.load_weights(p, path, sha(path), digest, device)
    else:
        checkpoint._atomic_save(path, dict(schema=model.SCHEMA, plan_sha256=digest, state_sha256=state,
                                device=str(device), peers=p["peers"], teacher=p["teacher"], control=p["mining_control"],
                                files=files, weights=weights))
    ep = out / "endpoint.json"
    end = dict(plan_sha256=digest, state_sha256=state, checkpoint_sha256=sha(path), files=files,
               weights={a: w.item() for a, w in weights.items()}, fits=diagnostics, global_gain=gain, device=str(device))
    if replay:
        if read(ep) != end:
            raise ArithmeticError("CUDA replay changed the vocal fits")
        save(out / "recovery-verification.json", dict(plan_sha256=digest, endpoint_sha256=sha(ep),
                                                      identical_coefficients=True, device=str(device)))
    else:
        save(ep, end)
    print("Vocal residual gains", end["weights"], flush=True)


def assess(p, digest, out, children, label):
    peers = fader_null.peer_models(children)
    device = next(peers.parameters()).device
    end = read(out / "endpoint.json")
    weights = model.load_weights(p, out / "vocals.pt", end["checkpoint_sha256"], digest, device)
    gain = teacher_gain(p, device)
    scoring.score_panel(p, digest, out, children, label, device,
                        lambda m, r, s: measure(peers, m, r, s, device, gain, weights))


def summarize_results(p, digest, out, all_arms, pairs):
    ep = out / "endpoint.json"
    files, panels, coverage = {}, {}, {}
    for label in ("development", "transfer"):
        docs = []
        for i, item in enumerate(p[label]):
            f = out / label / f"{i:03}.json"
            doc = read(f)
            if (doc["item"] != item or doc["plan_sha256"] != digest or doc["endpoint_sha256"] != sha(ep)
                    or doc["device"] != "cuda:0"):
                raise ValueError("Changed full-song vocal measurements")
            rows = [doc["song"], *(g[k] for g in doc["guards"] for k in KINDS[1:])]
            if any(r["errors"][a][:2] != r["errors"]["teacher"][:2] for r in rows for a in all_arms):
                raise ArithmeticError("A frozen Drums or Bass measurement changed")
            docs.append(doc)
            files[label + "/" + f.name] = sha(f)
        panels[label] = {a + "_vs_" + b: scoring.summarize(docs, a, b, p["seed"]) for a, b in pairs}
        coverage[label] = dict(songs=len(docs), frames=sum(x["song"]["frames"] for x in docs))
    return files, panels, coverage


def report(p, digest, out):
    ep = out / "endpoint.json"
    end = read(ep)
    if end["plan_sha256"] != digest or sha(out / "vocals.pt") != end["checkpoint_sha256"]:
        raise ValueError("Changed vocal residual endpoint")
    all_arms = (*model.ARMS, model.CONTROL)
    pairs = [(a, b) for a in all_arms for b in ("parent", "teacher")]
    pairs += [(a, model.CONTROL) for a in model.ARMS] + [("teacher", "parent")]
    files, panels, coverage = summarize_results(p, digest, out, all_arms, pairs)
    criteria = {}
    for a in model.ARMS:
        t = panels["transfer"][a + "_vs_teacher"]
        def meets(k, n):
            return t[k]["mean"] is not None and t[k]["mean"] >= n
        dev = panels["development"][a + "_vs_teacher"]["vocals"]["mean"]
        criteria[a] = dict(vocals=meets("vocals", .035) and t["vocals"]["ci975"][0] > 0,
                           other=meets("other", .025), four=meets("four_stems", .0125),
                           vocal_solo=meets("vocal_solo", -.10), vocal_absent=meets("vocal_absent", -.10),
                           development=dev is not None and dev >= -.01, frozen_drums_and_bass=True)
    passed = {a: all(checks.values()) for a, checks in criteria.items()}
    save(out / "result.json", dict(plan_sha256=digest, endpoint_sha256=sha(ep), fit_device=end["device"],
                                  files=files, panels=panels, coverage=coverage, criteria=criteria,
                                  qualified_arms=passed, qualifies=any(passed.values())))
    print("Held vocal residual comparison", passed, flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("fit","replay","score","report"))
    cli.add_argument("--plan",type=Path,required=True)
    cli.add_argument("--sha256",required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--panel",choices=("development","transfer"))
    a=cli.parse_args()
    p=read(a.plan)
    if (sha(a.plan)!=a.sha256 or p["schema"]!=model.SCHEMA or p["fit_device"]!="cuda" or tuple(p["objective"]["arms"])!=model.ARMS
            or (a.stage=="score")!=(a.panel is not None) or any(sha(f)!=h for f,h in (p["source_bindings"]|p["input_bindings"]).items())):
        raise ValueError("Changed vocal residual plan or stage")
    allowed(p)
    a.output.mkdir(parents=True,exist_ok=True)
    if a.stage=="report":
        report(p,a.sha256,a.output)
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("Registered vocal residual GPU unavailable")
    configure(p["seed"],"cuda")
    if runtime("cuda")!=p["training_runtime"]:
        raise ValueError("Changed vocal residual runtime")
    children=systems(p,"cuda")
    if a.stage=="score":
        assess(p,a.sha256,a.output,children,a.panel)
    else:
        with record_lock(a.output/"fit.lock"):
            fit(p,a.sha256,a.output,children,a.stage=="replay")


if __name__=="__main__":
    main()
