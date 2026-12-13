"""Evaluate all three learned gain laws against the same recorded CUDA controls."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from . import disagreement_fusion as model
from . import disagreement_fusion_metrics as scores
from . import inward_protection_evaluation as original
from . import reverse_context_fusion_training as direction
from .peer_readout_training import allowed, read, record_lock, save, sha
from .perpendicular_bass_training import require_cuda
from .reverse_context_fusion_playback import load_weights
from .rhythm_frozen import configure_gpu


def fingerprint(row):
    data = json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def is_hash(value):
    return scores.control._digest(value)


def bound(entry, inputs, expected=None):
    path = entry["path"]
    if ((expected is not None and entry["sha256"] != expected)
            or inputs.get(path) != entry["sha256"] or sha(path) != entry["sha256"]):
        raise ValueError("An authenticated reference changed")
    return read(path)


def addresses(p, fit, pilot):
    inputs = p["input_bindings"]
    if fit["fusion_addresses"] != p["fusion_addresses"] or pilot["inward_addresses"] != p["inward_addresses"]:
        raise ValueError("Changed clip selection")
    artists = bound(fit["fusion_addresses"], inputs)["fit"]
    held = bound(pilot["inward_addresses"], inputs)["held"]
    evaluation = [v for group in held.values() for v in group]
    if (len(artists) != 64 or len({a["artist"] for a in artists}) != 64
            or sum(x["root"] == "commercial_training" for x in artists) != 32
            or any(len(a["clips"]) != 1 or a["artist"] != a["clips"][0]["artist"] for a in artists)
            or {g: len(v) for g, v in held.items()} != scores.RULE["development"]
            or len({v["artist"] for v in evaluation}) != 104
            or any(len(v["offsets"]) != 2 or len(set(v["offsets"])) != 2 for v in evaluation)
            or {v["artist"] for v in artists} & {v["artist"] for v in evaluation}
            or {v["clips"][0]["id"] for v in artists} & {v["id"] for v in evaluation}
            or held != pilot["held"] or held != p["held"]):
        raise ValueError("Invalid or overlapping artist schedule")
    return artists


def historical(p):
    ref = p["fixed_results"]
    root = Path(ref["path"]).parent
    old = bound(ref, p["input_bindings"])
    proof = bound(p["fixed_proof"], p["input_bindings"])
    if (proof["plan_sha256"] != scores.PILOT or proof["result_sha256"] != ref["sha256"]
            or old["plan_sha256"] != scores.PILOT or proof["checked_statistics"] != 208
            or proof["physical_inputs"] != 1872 or proof["prior_controls"] != 1872
            or proof["replayed_inputs"] != 18 or proof["optimizer_updates"] or proof["analytic_fits"]
            or len(old["files"]) != 104 or proof["deployment_qualified"] is not False):
        raise ValueError("Missing fixed-Drums controls")
    records = {}
    for group, items in p["held"].items():
        for index, item in enumerate(items):
            key = f"{group}/{index:03}.json"
            file = root / key
            if p["input_bindings"].get(str(file)) != old["files"][key] or sha(file) != old["files"][key]:
                raise ValueError("Changed fixed-Drums recording")
            doc = read(file)
            expected = dict(plan_sha256=scores.PILOT, endpoint_sha256=scores.ENDPOINT, group=group,
                            index=index, item=item, device="cuda:0")
            if (doc.pop("content_sha256", None) != fingerprint(doc)
                    or any(doc[k] != v for k, v in expected.items())
                    or [c["offset"] for c in doc["cuts"]] != item["offsets"]):
                raise ValueError("The artist controls do not match")
            for cut in doc["cuts"]:
                if set(cut["views"]) != set(scores.KINDS):
                    raise ValueError("Incomplete control excerpt")
                for kind, view in cut["views"].items():
                    scores.control.validate(kind, view)
            records[key] = doc["cuts"]
    return records


def validate(p, plan, digest):
    if (sha(plan) != digest or read(plan) != p or p["schema"] != scores.RULE["schema"]
            or p["objective"] != scores.RULE or p["seed"] != scores.RULE["seed"]
            or p["score_device"] != "cuda" or p["fit_device"] != "cuda" or p["workers"] != 1
            or p["batch_size"] != 1 or p["analytic_fits"] != 3 or type(p["optimizer_updates"]) is not int
            or p["optimizer_updates"] != 0):
        raise ValueError("Use the registered GPU fit and evaluation")
    allowed(p)
    inputs, sources = p["input_bindings"], p["source_bindings"]
    if not inputs or not sources or set(inputs) & set(sources):
        raise ValueError("Incomplete identity records")
    decision = bound(p["proposal"], inputs, scores.PROTOCOL)
    pilot = bound(p["fixed_plan"], inputs, scores.PILOT)
    fit = bound(p["original_fit"], inputs, scores.ORIGINAL)
    endpoint = bound(p["reverse_endpoint"], inputs, scores.ENDPOINT)
    original_state = p["original_moments"]
    if (decision["rule"] != scores.RULE or decision["new_renders"] != 0 or decision["fits"] != 0
            or decision["origin"] != scores.ORIGINAL or decision["pilot"] != scores.PILOT
            or decision["endpoint"] != scores.ENDPOINT or endpoint["plan_sha256"] != scores.ORIGINAL
            or endpoint["fit_artists"] != 64 or endpoint["training_device"] != "cuda:0"
            or original_state["sha256"] != scores.MOMENTS or inputs.get(original_state["path"]) != scores.MOMENTS
            or len(decision["inputs"]) != 18 or any(inputs.get(f) != h for f, h in decision["inputs"].items())):
        raise ValueError("Wrong calibration or protocol")
    fields = ("models", "manifest", "valid", "training_runtime", "gpu_uuid", "peers", "child_state_sha256",
              "initial_state_sha256", "target_source", "commercial_training", "vocal_stream_block_samples",
              "refine_vocal_roundoff", "teacher_gain", "domain_control")
    if (any(p[k] != fit[k] or p[k] != pilot[k] for k in fields)
            or not set(fit["stop_files"] + pilot["stop_files"]) <= set(p["stop_files"])
            or p["reverse_endpoint"] != pilot["reverse_endpoint"]
            or (direction.SIZE, direction.START, direction.STOP) != (296960, 120832, 176128)
            or model.METHODS != scores.RULE["methods"] or direction.KINDS != scores.KINDS[:7]
            or list(direction.fusion.EDGES) != scores.RULE["bands"] or direction.fusion.TAPS != 513
            or model.BLOCK != model.protection.bounds.BLOCK or model.BLOCK != scores.RULE["block"]
            or [0, *model.ensemble.OFFSETS] != scores.RULE["origins"]):
        raise ValueError("Inconsistent training or rendering configuration")
    for f, expected in (sources | inputs).items():
        if sha(f) != expected:
            raise ValueError("Altered input or source")
    return addresses(p, fit, pilot), historical(p)


def load_endpoint(p, digest, out):
    require_cuda(p)
    result, snapshot, replay = out / "endpoint.json", out / "fit-state.json", out / "recovery-verification.json"
    fitted = read(result)
    proof = dict(plan_sha256=digest, endpoint_sha256=sha(result), checkpoint_sha256=sha(snapshot),
                 device="cuda:0", exact_cuda_replay=True, artists=64, physical_inputs=448, repeated_fits=3)
    if (read(replay) != proof or fitted["checkpoint_sha256"] != sha(snapshot) or fitted["plan_sha256"] != digest
            or fitted["gpu_uuid"] != p["gpu_uuid"] or fitted["device"] != "cuda:0" or fitted["analytic_fits"] != 3
            or fitted["optimizer_updates"] or set(fitted["options"]) != set(model.METHODS)
            or fitted["physical_inputs"] != 448 or fitted["artists"] != 64):
        raise ValueError("Expected a verified CUDA replay")
    theta = {}
    for name, dim in model.METHODS.items():
        item = fitted["options"][name]
        vector = torch.tensor(item["coefficients"], device="cuda", dtype=torch.float64)
        if (vector.shape != (dim,) or item["dimension"] != dim or not 0. <= item["kkt"] <= 2.e-10
                or not torch.isfinite(vector).all() or (vector < 0.).any() or (vector > .5).any()
                or direction.tensor_hash(vector) != item["weights_sha256"]):
            raise ValueError("Unverified fitted gains")
        theta[name] = vector
    return theta


def match(row, history, kind):
    scores.validate_view(kind, row)
    if (any(row[k] != history[k] for k in ("frames", "target_energy", "mix_energy", "exact_residual"))
            or any(row[k][arm] != history[k][arm] for k in ("errors", "hashes", "drum_hashes")
                   for arm in ("fixed", "released"))
            or row["proofs"]["fixed"] != history["proofs"]["fixed"]
            or row["raw_sha256"] != history["hashes"]["raw"]):
        raise ArithmeticError("The fixed waveforms, errors or protection counts changed")


def observe(p, renderer, theta, weights, wave, targets, kind, history):
    require_cuda(p)
    a, r, d = model.full.members(wave.numpy(), renderer.render)
    x = wave.to("cuda")
    single, base, backward = [torch.from_numpy(y).to("cuda") for y in (a, r, d)]
    first, stop = direction.START, direction.STOP
    source = x[:, first:stop]
    released = base[..., first:stop]
    truth = targets[..., first:stop].to("cuda", torch.float64)
    bands = direction.bands(base, backward, first, stop)
    raw = direction.estimate(x, base, bands, weights, first, stop)
    signals, proofs = {"released": released}, {}
    signals["fixed"], proofs["fixed"] = model.protection.protect(source, released, raw)
    for name, design in model.features(x, single, base, backward, first, stop, scores.METHODS):
        signals[name], proofs[name] = model.estimate(source, released, design, theta[name])
    if any(y.device != torch.device("cuda:0") or not torch.isfinite(y).all()
           or not torch.equal(y[3], source - ((y[0] + y[1]) + y[2])) for y in signals.values()):
        raise ArithmeticError("Invalid waveform or residual")
    row = dict(frames=stop-first, mix_energy=source.double().square().sum().item(),
               target_energy=truth.square().sum((1, 2)).tolist(), exact_residual=True, proofs=proofs,
               errors={k: (y.double() - truth).square().sum((1, 2)).tolist() for k, y in signals.items()},
               hashes={k: direction.tensor_hash(y) for k, y in signals.items()},
               drum_hashes={k: direction.tensor_hash(y[0]) for k, y in signals.items()},
               raw_sha256=direction.tensor_hash(raw))
    match(row, history, kind)
    return row


@torch.inference_mode()
def evaluate(p, digest, out, history):
    theta = load_endpoint(p, digest, out)
    ref = p["reverse_endpoint"]
    weights = torch.from_numpy(load_weights(ref["path"], ref["sha256"], ref["plan_sha256"], "reverse")).to("cuda")
    engine = direction.Renderer(p)
    fitted = sha(out / "endpoint.json")
    groups, files, repeats = {}, {}, {}

    def cut(item, offset, prior):
        require_cuda(p)
        data = engine.material(item | dict(offset=offset))
        views = {k: observe(p, engine, theta, weights, x, target, k, prior["views"][k])
                 for k, x, target in original.waveforms(data)}
        return dict(offset=offset, views=views)

    for group, artists in p["held"].items():
        groups[group] = []
        folder = out / group
        folder.mkdir(exist_ok=True)
        for i, item in enumerate(artists):
            require_cuda(p)
            key = f"{group}/{i:03}.json"
            path = out / key
            identity = dict(group=group, index=i, item=item, plan_sha256=digest, endpoint_sha256=fitted,
                            comparison_sha256=p["fixed_results"]["sha256"], device="cuda:0")
            with record_lock(path.with_suffix(".lock")):
                if path.exists():
                    doc = read(path)
                    if (doc.pop("content_sha256", None) != fingerprint(doc)
                            or any(doc[k] != v for k, v in identity.items()) or set(doc) != set(identity) | {"cuts"}):
                        raise ValueError("Unauthenticated resumed playback")
                    for a, b in zip(doc["cuts"], history[key], strict=True):
                        if a["offset"] != b["offset"] or set(a["views"]) != set(scores.KINDS):
                            raise ValueError("Wrong physical views")
                        for kind, view in a["views"].items():
                            match(view, b["views"][kind], kind)
                else:
                    doc = identity | dict(cuts=[cut(item, off, old) for off, old
                                                in zip(item["offsets"], history[key], strict=True)])
                    require_cuda(p)
                    save(path, doc | dict(content_sha256=fingerprint(doc)))
                groups[group].append(doc)
                files[key] = sha(path)
            print("Development playback", group, i + 1, len(artists), flush=True)
    for group, items in p["held"].items():
        item = items[0]
        again = cut(item, item["offsets"][0], history[f"{group}/000.json"][0])
        if again != groups[group][0]["cuts"][0]:
            raise ArithmeticError("Repeated held passage changed")
        repeats[group] = fingerprint(again)
    results = scores.summarize(groups)
    require_cuda(p)
    save(out / "result.json", dict(plan_sha256=digest, endpoint_sha256=fitted, files=files, repeats=repeats,
        device="cuda:0", physical_inputs=1872, prior_controls=1872, repeat_inputs=18, outcomes=results,
        optimizer_updates=0, analytic_fits=3, repeated_fits=3, deployment_qualified=False))
    print("Development decision", results["qualifies"], flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    p = read(args.plan)
    _, history = validate(p, args.plan, args.sha256)
    require_cuda(p)
    configure_gpu(p)
    with record_lock(args.output / "run.lock"):
        if (args.output / "result.json").exists():
            raise FileExistsError("Refusing to replace a completed evaluation")
        evaluate(p, args.sha256, args.output, history)


if __name__ == "__main__":
    main()
