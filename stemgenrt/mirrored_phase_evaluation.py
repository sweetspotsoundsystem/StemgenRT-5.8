"""Reproduce a training-only screen of three-pass frequency rotations.

The first batch also runs the frozen fourth backward pass as a cost reference.
The second batch contains two opposite phases, with and without sample offsets.
Each rotation proposal itself uses exactly three complete model evaluations.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from . import checkpoint
from . import concurrent_origins as streams
from . import inward_protected_full_songs as backwards
from . import mirrored_phase as phase
from . import mirrored_phase_metrics as metrics
from . import native_origin_replay as native
from . import sample_phase_fir_training as inputs
from .peer_readout_training import allowed, read, record_lock, save, sha
from .rhythm_frozen import configure_gpu

RULE = metrics.RULE
KINDS, SYSTEMS, ROLES = metrics.KINDS, metrics.SYSTEMS, metrics.ROLES
HISTORICAL = {"natural": "natural", "vocals_solo": "vocal_solo", "vocals_absent": "vocal_absent"}
WIDTH = RULE["frames"]
OUTPUT = (len(SYSTEMS), 4, 2, WIDTH)


def bound(reference):
    if sha(reference["path"]) != reference["sha256"]:
        raise ValueError("The upstream record changed")
    return read(reference["path"])


def validate(plan, digest, path):
    if (sha(path) != digest or read(path) != plan or plan["schema"] != metrics.SCHEMA
            or plan["objective"] != RULE or tuple(phase.OFFSETS) != tuple(RULE["shifts"])
            or (inputs.SIZE, inputs.START, inputs.STOP) != (WIDTH, RULE["start"], RULE["stop"])
            or plan["score_device"] != "cuda" or plan["optimizer_updates"] != 0
            or plan["analytic_fits"] != 0 or plan["fit_device"] is not None
            or not math.isfinite(plan["teacher_gain"]) or plan["vocal_stream_block_samples"] != 32768
            or not plan["refine_vocal_roundoff"]):
        raise ValueError("Wrong device, protocol or separator settings")
    allowed(plan)
    metrics.clip_schedule(plan["clips"])
    history = bound(plan["history"])
    original = bound(plan["original_plan"])
    if (plan["clips"] != original["clips"] or history["plan_sha256"] != plan["original_plan"]["sha256"]
            or len(history["files"]) != 140 or history["optimizer_updates"] != 0
            or any(plan[k] != original[k] for k in ("training_runtime", "gpu_uuid", "target_source",
                    "commercial_training", "teacher_gain", "models", "manifest", "peers", "shrinkage"))):
        raise ValueError("Historical model, crops or training records changed")
    for key in ("reverse_endpoint", "native_graph"):
        ref = plan[key]
        if sha(ref["path"]) != ref["sha256"]:
            raise ValueError("Incorrect playback reference")
    return history


def reference_item(plan, history, index):
    rel = f"clips/{index:03d}.json"
    path = Path(plan["history"]["path"]).parent / rel
    row = bound(dict(path=str(path), sha256=history["files"][rel]))
    if (row["item"] != plan["clips"][index] or row["plan_sha256"] != history["plan_sha256"]
            or row["device"] != "cuda:0" or row["optimizer_updates"] or set(row["views"]) != set(HISTORICAL.values())):
        raise ValueError("Wrong matched training excerpt")
    return row


def physical(media, kind):
    if kind not in KINDS:
        raise ValueError("Unknown physical input")
    stems = torch.stack([media[k] for k in ROLES])
    if stems.shape != (4, 2, WIDTH) or stems.dtype != torch.float32 or stems.device.type != "cpu":
        raise ValueError("Expected a complete float32 stereo reference excerpt")
    if kind == "natural":
        return media["mixture"], stems
    role, mode = kind.split("_")
    j = ROLES.index(role)
    solo = torch.zeros_like(stems)
    solo[j].copy_(stems[j])
    if mode == "solo":
        return stems[j], solo
    return media["mixture"] - stems[j], stems - solo


def augmented(dry, render_many):
    """Share the existing three unrotated renders with the four-pass control."""
    extra = []
    def render_batch(waves):
        if len(waves) == 3 and not extra:
            job = [*waves, np.ascontiguousarray(dry[:, ::-1])]
            result = render_many(job)
            if len(result) != 4:
                raise ValueError("Missing the backward control")
            raw = phase.checked_render(job[3], lambda _: result[3])
            extra.append(np.ascontiguousarray(raw[..., ::-1]))
            return result[:3]
        if len(waves) != 4 or len(extra) != 1:
            raise ValueError("Unexpected portfolio of phase trials")
        return render_many(waves)
    output = phase.views(dry, render_batch)
    if len(extra) != 1:
        raise ValueError("The fourth control was not measured")
    return output, extra[0]


def add_backward(dry, output, reverse, weights):
    single, released = output["original"], output["released"]
    if torch.is_tensor(weights):
        if weights.device.type != "cuda":
            raise ValueError("CUDA weights required for the experimental reference")
        parts = backwards.slices(dry, single, released, reverse, weights)
        output["inward"] = np.concatenate([y["inward"].cpu().numpy() for _, _, y, _ in parts], -1)
    else:
        comparison, proof = native.stems(dry, single, released, reverse, weights)
        if proof["inward"] != 8 * math.ceil(dry.shape[-1] / 1024):
            raise ValueError("Incomplete native control")
        output["inward"] = comparison["inward"]
    if tuple(output) != SYSTEMS:
        raise ValueError("Missing separator arm")
    return output


def match_history(fresh, prior):
    for k in ("frames", "mix_energy", "target_energy"):
        if fresh[k] != prior[k]:
            raise ArithmeticError("Mismatch in target energies or score region")
    for name, reference in (("original", "original"), ("released", "offset")):
        if (prior["additive"][reference] is not True or fresh["exact_residual"] is not True
                or fresh["source_sha256"][name] != prior["source_sha256"][reference]
                or fresh["errors"][name] != prior["errors"][reference]):
            raise ArithmeticError("Changed historical prediction, alignment or error")


def measurement(dry, truth, outputs):
    def energy(tensor):
        return tensor.double().square().sum((-1, -2)).cpu().tolist()
    active = slice(inputs.START, inputs.STOP)
    target = truth[..., active].to(device="cuda", dtype=torch.float64)
    row = dict(mix_energy=energy(dry[..., active].to("cuda")), target_energy=energy(target),
               frames=target.shape[-1], exact_residual=True, errors={}, source_sha256={})
    for key, values in outputs.items():
        y = torch.from_numpy(phase.checked_render(dry.numpy(), lambda _, v=values: v))
        row["errors"][key] = energy(y[..., active].to("cuda", torch.float64) - target)
        row["source_sha256"][key] = checkpoint.state_sha256(dict(zip(ROLES, y, strict=True)))
    metrics.validate_measurement(row)
    return row


def compare(host, device):
    if host.shape != device.shape or host.dtype != np.float32 or device.dtype != np.float32:
        raise ValueError("Wrong shapes or types in paired playback")
    if not np.isfinite(host).all() or not np.isfinite(device).all():
        raise ArithmeticError("Nonfinite playback")
    baseline = device.astype(np.float64)
    error = np.abs(host.astype(np.float64) - baseline)
    limit = RULE["absolute"] + RULE["relative"] * np.abs(baseline)
    return dict(peak=float(error.max()), outside=int((error > limit).sum()), samples=error.size,
                native_sha256=native.digest(host), cuda_sha256=native.digest(device))


def native_worker(path, digest, wave_sha):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or torch.cuda.is_available():
        raise RuntimeError("Use a CUDA-hidden child for ONNX playback")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    p = read(path)
    validate(p, digest, path)
    dry = native.read_audio(sys.stdin.buffer, (2, WIDTH))
    if native.digest(dry) != wave_sha:
        raise ValueError("Wrong native input")
    ref = p["reverse_endpoint"]
    weights = backwards.read_weights(ref["path"], ref["sha256"], ref["plan_sha256"], "reverse")
    with native.session(p) as host:
        def perform(waves):
            items = []
            for x in waves:
                allowed(p)
                items.append(native.playback.stream(host, x))
            return items
        base, reverse = augmented(dry, perform)
    results = add_backward(dry, base, reverse, weights)
    allowed(p)
    native.write_audio(sys.stdout.buffer, np.stack([results[k] for k in SYSTEMS]))


def paired(path, digest, wave, reference):
    command = [sys.executable, "-Bu", "-m", "stemgenrt.mirrored_phase_evaluation", "native",
               "--plan", str(path), "--sha256", digest, "--input-hash", native.digest(wave)]
    result = subprocess.run(command, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
                            input=wave.tobytes(), stdout=subprocess.PIPE, check=True)
    if len(result.stdout) != 4 * math.prod(OUTPUT):
        raise ArithmeticError("Incomplete native comparison")
    host = np.frombuffer(result.stdout, dtype=np.float32).reshape(OUTPUT)
    report = {}
    for name, data in zip(SYSTEMS, host, strict=True):
        phase.checked_render(wave, lambda _, value=data: value)
        report[name] = compare(data, reference[name])
    return report


def summarize_native(values):
    expected = {f"{i:03d}/{kind}" for i in RULE["native_cases"] for kind in RULE["native_inputs"]}
    if set(values) != expected or any(set(case) != set(SYSTEMS) for case in values.values()):
        raise ValueError("Incomplete paired comparison")
    totals = {}
    for name in SYSTEMS:
        records = [view[name] for view in values.values()]
        size = 4 * 2 * WIDTH
        for r in records:
            if (r["samples"] != size or type(r["outside"]) is not int or not 0 <= r["outside"] <= size
                    or not math.isfinite(r["peak"]) or r["peak"] < 0
                    or (r["outside"] and r["peak"] <= RULE["absolute"])
                    or any(len(bytes.fromhex(r[k])) != 32 for k in ("native_sha256", "cuda_sha256"))):
                raise ValueError("Invalid playback counts")
        totals[name] = dict(samples=len(records)*size, outside=sum(z["outside"] for z in records),
                            peak=max(z["peak"] for z in records))
    return totals


@torch.inference_mode()
def run(path, digest, out):
    p = read(path)
    history = validate(p, digest, path)
    configure_gpu(p)
    (out/"excerpts").mkdir(parents=True, exist_ok=True)
    renderer = inputs.Renderer(p)
    actor = streams.Concurrent(renderer)
    weights = backwards.load_weights(p)
    cases, comparisons, tasks, files = [], {}, {}, {}
    def poll(wait=False):
        for key, job in list(tasks.items()):
            if wait or job.done():
                values = job.result()
                comparisons[key] = values
                del tasks[key]
                print("native", key, sum(x["outside"] for x in values.values()), flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i, item in enumerate(p["clips"]):
            allowed(p)
            old = reference_item(p, history, i)
            f = out / "excerpts" / f"{i:03d}.json"
            with record_lock(f.with_suffix(".lock")):
                if f.exists():
                    raise FileExistsError("Start with an unscored training panel")
                media = renderer.material(item)
                results = {}
                for kind in KINDS:
                    allowed(p)
                    poll()
                    wave, truth = physical(media, kind)
                    dry = wave.numpy()
                    base, reverse = augmented(dry, actor.render_many)
                    output = add_backward(dry, base, reverse, weights)
                    results[kind] = measurement(wave, truth, output)
                    if kind in HISTORICAL:
                        match_history(results[kind], old["views"][HISTORICAL[kind]])
                    if i in RULE["native_cases"] and kind in RULE["native_inputs"]:
                        tasks[f"{i:03d}/{kind}"] = pool.submit(paired, path, digest, dry, output)
                    del wave, truth, dry, base, reverse, output
                value = dict(plan_sha256=digest, index=i, views=results, device="cuda:0", optimizer_updates=0,
                             historical_sha256=history["files"][f"clips/{i:03d}.json"],
                             distinct_model_renders=RULE["unique_renders"] * len(KINDS))
                save(f, value)
                cases.append(results)
                files[f.name] = sha(f)
            print(datetime.now(timezone.utc).isoformat(), i+1, "of", len(p["clips"]), flush=True)
        poll(True)
    allowed(p)
    verification = summarize_native(comparisons)
    domains = metrics.summarize(p["clips"], cases)
    numerical = all(t["outside"] == RULE["allowed_exceptions"] for t in verification.values())
    approved = numerical and all(v["passed"] for v in domains.values())
    report = dict(plan_sha256=digest, files=files, controls=comparisons, native=verification,
                  domains=domains, passed_pilot=approved, physical_inputs=len(cases)*len(KINDS),
                  matched_predictions=len(cases)*len(HISTORICAL)*2, exact_residual=True,
                  stream_counters=actor.counters(), optimizer_updates=0, analytic_fits=0, deployment_qualified=False)
    save(out/"result.json", report)
    print("Passed pilot", approved, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("score", "native"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--input-hash")
    args = parser.parse_args()
    if args.stage == "native" and args.input_hash and not args.output:
        native_worker(args.plan, args.sha256, args.input_hash)
    elif args.stage == "score" and args.output and not args.input_hash:
        run(args.plan.resolve(), args.sha256, args.output)
    else:
        parser.error("Scoring requires --output. Native playback requires --input-hash.")


if __name__ == "__main__":
    main()
