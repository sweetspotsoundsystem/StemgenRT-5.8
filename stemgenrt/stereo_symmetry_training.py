"""Fit global symmetry strengths on CUDA and assess all four full-song estimates."""
import argparse
import os
from pathlib import Path

import numpy as np
import torch

from . import checkpoint, drum_conditioned_bass as cascade, fader_null, reciprocal_training as reciprocal
from . import stereo_symmetry_cascade as model
from .bandwise_drum_blend import teacher_gain
from .joint_residual_training import check_track, read_audio
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, record_lock, save, sha
from .vocal_symmetry_training import systems

KINDS = ("ordinary", "solo", "absent", "drum_solo", "drum_absent")


@torch.inference_mode()
def measure(peers, mix, truth, start, gain, device, weights=None):
    original, sources = model.branches(peers, mix, device, gain, model.GROUPS["group"])
    arms = tuple(model.GROUPS)
    zeros = lambda *shape: torch.zeros(*shape, device=device, dtype=torch.float64)
    mass, signal = zeros(len(mix)), zeros(len(mix), 4)
    errors = {k: zeros(len(mix), 4) for k in ("parent", "teacher", *(arms if weights is not None else ()))}
    closure = dict.fromkeys(errors, 0.)
    moments = {k: zeros(len(mix), 4, 2) for k in arms}
    for left in range(start, mix.shape[-1], cascade.BLOCK):
        sl = slice(left, left + cascade.BLOCK)
        pack = lambda three: torch.stack([v[..., sl].to(device) for v in three], 1)
        fields = {op: pack(value) for op, value in sources.items()}
        x = mix[..., sl].to(device)
        refs = torch.stack([truth[s][..., sl].to(device) for s in fader_null.SOURCES], 1).double()
        mass += x.double().square().sum((1, 2))
        signal += refs.square().sum((2, 3))
        baseline = fields["identity"]
        teacher = model.complete(x, baseline)
        err = teacher.double() - refs
        outputs = {"parent": model.complete(x, pack(original)), "teacher": teacher}
        for arm in arms:
            shift = model.direction(fields, arm)
            if weights is None:
                full = torch.cat((shift, -shift.sum(1, keepdim=True)), 1)
                moments[arm] += torch.stack((full.square().sum((2, 3)), (err * full).sum((2, 3))), -1)
            else:
                pred = (baseline.double() + weights[arm] * shift).float()
                outputs[arm] = model.complete(x, pred)
        for arm, pred in outputs.items():
            errors[arm] += (pred.double() - refs).square().sum((2, 3))
            closure[arm] = max(closure[arm], float((pred.double().sum(1) - x).abs().amax()))
    if max(closure.values()) > 2e-6 or any(not torch.isfinite(t).all() for t in errors.values()):
        raise ArithmeticError("Invalid symmetry render or physical closure")
    return [dict(frames=mix.shape[-1] - start, signal=signal[i].tolist(), mix_energy=float(mass[i]),
                 errors={k: v[i].tolist() for k,v in errors.items()}, closure=closure,
                 **({"moments": {k: v[i].tolist() for k, v in moments.items()}} if weights is None else {}))
            for i in range(len(mix))]


def fit(p, digest, out, children, replay):
    peers = fader_null.peer_models(children)
    device = next(peers.parameters()).device
    if device.type != "cuda":
        raise RuntimeError("Symmetry fitting requires CUDA")
    gain = teacher_gain(p, device)
    tensor = lambda value: torch.tensor(value, device=device, dtype=torch.float64)
    accum = {arm: tensor([0., 0.]) for arm in model.GROUPS}
    folder = out / "artists"
    folder.mkdir(exist_ok=True)
    seen, files = set(), {}
    for i, item in enumerate(p["fit"]):
        allowed(p)
        path = folder / f"{i:03}.json"
        if not path.exists():
            if replay:
                raise ValueError("Missing symmetry calibration artist")
            track = children[0][item["id"]]
            check_track(track, item)
            rows = []
            for j, passage in enumerate(item["passages"]):
                allowed(p)
                at = passage["offset"]
                guards = j in (0, len(item["passages"]) - 1)
                mixes, refs = reciprocal.views(read_audio(track, at, p, seen), guards)
                measured = measure(peers, mixes, refs, p["warmup_samples"], gain, device)
                rows.extend(dict(kind=k, offset=at, **v) for k, v in zip(KINDS if guards else KINDS[:1], measured, strict=True))
            save(path, dict(plan_sha256=digest, device=str(device), item=item, rows=rows))
        doc = read(path)
        if doc["item"] != item or doc["plan_sha256"] != digest or doc["device"] != str(device):
            raise ValueError("Changed symmetry fitting artist")
        files[path.name] = sha(path)
        for kind, fraction in zip(KINDS, (.8, .05, .05, .05, .05), strict=True):
            rows = [r for r in doc["rows"] if r["kind"] == kind]
            if len(rows) != (8 if kind == "ordinary" else 2):
                raise ValueError("Incomplete real calibration views")
            floor = (1e-4 * tensor([r["mix_energy"] for r in rows]).sum()).clamp_min(1e-12)
            scale = tensor([r["errors"]["teacher"] for r in rows]).sum(0).clamp_min(floor)
            for arm, total in accum.items():
                coefficients = tensor([r["moments"][arm] for r in rows]).sum(0) / scale[:, None]
                total += fraction * coefficients.mean(0) / len(p["fit"])
        print("GPU symmetry calibration", i + 1, item["artist"], flush=True)
    allowed(p)
    weights = {arm: model.fit_strength(value).cpu() for arm, value in accum.items()}
    state = checkpoint.state_sha256(weights)
    path = out / "symmetry.pt"
    if replay or path.exists():
        old = model.load_weights(p, path, sha(path), digest, device)
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["files"] != files or any(not torch.equal(w, old[k].cpu()) for k,w in weights.items()):
            raise ValueError("Changed recovered symmetry strengths")
    else:
        checkpoint._atomic_save(path, dict(schema=model.SCHEMA, plan_sha256=digest, device=str(device), peers=p["peers"],
                                teacher=p["teacher"], weights=weights, state_sha256=state, files=files))
    end = dict(plan_sha256=digest, device=str(device), global_gain=gain, checkpoint_sha256=sha(path), state_sha256=state,
               weights={k: float(w) for k,w in weights.items()}, moments={k:v.tolist() for k,v in accum.items()}, files=files)
    if replay:
        if end != read(out / "endpoint.json"):
            raise ArithmeticError("CUDA symmetry replay differs")
        save(out / "recovery-verification.json", dict(plan_sha256=digest, device=str(device), identical_coefficients=True,
                                                      endpoint_sha256=sha(out / "endpoint.json")))
    else:
        save(out / "endpoint.json", end)
    print("Fitted strengths", end["weights"], flush=True)


def assess(p, digest, out, children, label):
    peers = fader_null.peer_models(children)
    device = next(peers.parameters()).device
    end = read(out / "endpoint.json")
    weights = model.load_weights(p, out / "symmetry.pt", end["checkpoint_sha256"], digest, device)
    gain = teacher_gain(p, device)
    reciprocal.score_panel(p, digest, out, children, label, device,
                           lambda mix, refs, start: measure(peers, mix, refs, start, gain, device, weights))


def four_interval(docs, arm, seed):
    roots = sorted({d["item"]["root"] for d in docs})
    rng = np.random.default_rng(seed)
    samples = []
    for root in roots:
        v = np.asarray([value for d in docs if d["item"]["root"] == root and
                        (value := reciprocal.artist_metrics(d, arm, "teacher")["four_stems"]) is not None])
        if len(v) == 0:
            return [None, None]
        samples.append(v[rng.integers(len(v), size=(20000, len(v)))].mean(1))
    alpha = .05 / (2 * len(model.GROUPS))
    return np.quantile(np.mean(samples, axis=0), [alpha, 1 - alpha]).tolist()


def report(p, digest, out):
    ep = out / "endpoint.json"
    end = read(ep)
    if end["plan_sha256"] != digest or end["checkpoint_sha256"] != sha(out / "symmetry.pt"):
        raise ValueError("Unexpected symmetry endpoint")
    pairs = [(k, control) for k in model.GROUPS for control in ("teacher", "parent")] + [("teacher", "parent"), ("group", "swap"), ("group", "polarity")]
    files, coverage, panels, intervals = {}, {}, {}, {}
    for label in ("development", "transfer"):
        docs = []
        for i, item in enumerate(p[label]):
            f = out / label / f"{i:03}.json"
            doc = read(f)
            if doc["item"] != item or doc["plan_sha256"] != digest or doc["endpoint_sha256"] != sha(ep) or doc["device"] != "cuda:0":
                raise ValueError("Incomplete symmetry song evidence")
            docs.append(doc)
            files[label + "/" + f.name] = sha(f)
        coverage[label] = dict(artists=len(docs), frames=sum(k["song"]["frames"] for k in docs))
        panels[label] = {a + "_vs_" + b: reciprocal.summarize(docs, a, b, p["seed"]) for a, b in pairs}
        intervals[label] = {a: four_interval(docs, a, p["seed"]) for a in model.GROUPS}
    def ge(table, key, threshold):
        return table[key]["mean"] is not None and table[key]["mean"] >= threshold
    criteria = {}
    for arm in model.GROUPS:
        tab = panels["transfer"][arm + "_vs_teacher"]
        lower = intervals["transfer"][arm][0]
        criteria[arm] = dict(four=ge(tab, "four_stems", .06) and lower is not None and lower > 0,
                             bass=ge(tab, "bass", .03), development=ge(panels["development"][arm + "_vs_teacher"], "four_stems", 0),
                             **{k: ge(tab, k, -.02) for k in ("drums", "vocals", "other")},
                             **{k: ge(tab, k, -.10) for k in KINDS[1:]})
    passed = {k: all(v.values()) for k, v in criteria.items()}
    save(out / "result.json", dict(plan_sha256=digest, endpoint_sha256=sha(ep), fit_device=end["device"],
            panels=panels, coverage=coverage, four_intervals=intervals, criteria=criteria,
            qualified_arms=passed, qualifies=any(passed.values()), files=files))
    print("Held full-song stereo symmetry", passed, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("fit", "replay", "score", "report"))
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--panel", choices=("development", "transfer"))
    a = cli.parse_args()
    p = read(a.plan)
    if (sha(a.plan) != a.sha256 or p["schema"] != model.SCHEMA or p["fit_device"] != "cuda"
            or {k:list(v) for k,v in model.GROUPS.items()} != p["objective"]["arms"] or (a.stage == "score") != (a.panel is not None)
            or any(sha(f) != h for f,h in (p["source_bindings"] | p["input_bindings"]).items())):
        raise ValueError("Changed stereo symmetry plan or stage")
    allowed(p)
    a.output.mkdir(parents=True, exist_ok=True)
    if a.stage == "report":
        report(p, a.sha256, a.output)
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES") != p["gpu_uuid"] or torch.cuda.device_count() != 1 or not torch.cuda.is_available():
        raise RuntimeError("The registered symmetry GPU is unavailable")
    configure(p["seed"], "cuda")
    if runtime("cuda") != p["training_runtime"]:
        raise ValueError("Changed symmetry runtime")
    children = systems(p, "cuda")
    if a.stage == "score":
        assess(p, a.sha256, a.output, children, a.panel)
    else:
        with record_lock(a.output / "fit.lock"):
            fit(p, a.sha256, a.output, children, a.stage == "replay")


if __name__ == "__main__":
    main()
