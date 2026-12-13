"""Evaluate offset polarity on the original CUDA panel and compare full native playback."""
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
from . import mirrored_phase_evaluation as prior
from . import native_origin_replay as native
from . import offset_polarity as method
from . import offset_polarity_metrics as metrics
from . import sample_phase_fir_training as inputs
from .peer_readout_training import allowed, read, record_lock, save, sha
from .perpendicular_bass_training import require_cuda
from .rhythm_frozen import configure_gpu

RULE, SYSTEMS = metrics.RULE, method.ARMS
KINDS, ROLES = metrics.KINDS, metrics.ROLES
CONTROLS = ("original", "released", "equal")
WIDTH = RULE["frames"]
OUTPUT = (len(SYSTEMS), 4, 2, WIDTH)


def validate(p, digest, path, *, check_files=True):
    metrics.check_reference()
    if (sha(path) != digest or read(path) != p or p["schema"] != metrics.SCHEMA
            or p["objective"] != RULE or p["fit_device"] is not None or p["score_device"] != "cuda"
            or any(type(p[k]) is not int or p[k] != 1 for k in ("workers", "batch_size"))
            or (p.get("identity_check_only") and not check_files)
            or any(type(p[k]) is not int or p[k] != 0 for k in ("optimizer_updates", "analytic_fits"))
            or method.PRIMARY != RULE["primary"] or tuple(method.ORIGINS) != tuple(RULE["origins"])
            or list(method.PATTERNS[method.PRIMARY]) != RULE["signs"] or list(method.WEIGHTS) != RULE["weights"]
            or (inputs.SIZE, inputs.START, inputs.STOP) != (WIDTH, RULE["start"], RULE["stop"])):
        raise ValueError("Unexpected polarity, data or evaluation settings")
    allowed(p)
    parent, history, proof, rule = [prior.bound(p[k]) for k in
                                    ("phase_source", "phase_result", "phase_proof", "polarity_rule")]
    keys = ("training_runtime", "seed", "gpu_uuid", "target_source", "commercial_training", "clips", "teacher_gain",
            "models", "manifest", "peers", "shrinkage", "native_graph", "vocal_stream_block_samples",
            "refine_vocal_roundoff", "continued_source", "initial_state_sha256")
    if (p["phase_source"]["sha256"] != metrics.REFERENCE or parent["schema"] != prior.metrics.SCHEMA
            or parent["objective"] != prior.RULE or any(p[k] != parent[k] for k in keys)
            or not set(parent["stop_files"]) <= set(p["stop_files"]) or p["refine_vocal_roundoff"] is not True
            or p["vocal_stream_block_samples"] != 32768 or history["plan_sha256"] != metrics.REFERENCE
            or proof["plan_sha256"] != metrics.REFERENCE or proof["result_sha256"] != p["phase_result"]["sha256"]
            or proof["physical_inputs"] != 1260 or proof["checked_statistics"] != 260
            or len(history["files"]) != 140 or not history["exact_residual"] or proof["outside"] != 0
            or p["polarity_rule"]["sha256"] != metrics.FROZEN
            or rule["rule"] != RULE or rule["measurements_before_freeze"] != 0):
        raise ValueError("The original measured controls or frozen polarity choices changed")
    metrics.prior.clip_schedule(p["clips"])
    if check_files:
        if (not p["source_bindings"] or not p["input_bindings"]
                or set(p["source_bindings"]) & set(p["input_bindings"])):
            raise ValueError("Missing source inventory or ambiguous recording")
        for f, h in (p["source_bindings"] | p["input_bindings"]).items():
            if sha(f) != h:
                raise ValueError("Source or playback reference changed")
    return history


def reference_item(p, history, index):
    rel = f"{index:03d}.json"
    path = Path(p["phase_result"]["path"]).parent / "excerpts" / rel
    row = prior.bound(dict(path=str(path), sha256=history["files"][rel]))
    if (row["plan_sha256"] != metrics.REFERENCE or row["index"] != index or row["device"] != "cuda:0"
            or row["optimizer_updates"] or set(row["views"]) != set(KINDS)):
        raise ValueError("Unrecognized earlier score")
    return row


def match_history(current, old):
    for k in ("frames", "mix_energy", "target_energy", "exact_residual"):
        if current[k] != old[k] or current["exact_residual"] is not True:
            raise ArithmeticError("Changed input or physical target")
    for arm in CONTROLS:
        if any(current[k][arm] != old[k][arm] for k in ("source_sha256", "errors")):
            raise ArithmeticError("Changed control waveform, alignment or score")


def measurement(dry, truth, outputs):
    if tuple(outputs) != SYSTEMS:
        raise ValueError("Incomplete sign comparisons")

    def energy(data):
        return data.double().square().sum((-1, -2)).cpu().tolist()

    active = slice(inputs.START, inputs.STOP)
    target = truth[..., active].to(device="cuda", dtype=torch.float64)
    row = dict(mix_energy=energy(dry[..., active].to("cuda")), target_energy=energy(target),
               frames=target.shape[-1], exact_residual=True, errors={}, source_sha256={})
    for key, values in outputs.items():
        y = torch.from_numpy(method.checked_render(dry.numpy(), lambda _, v=values: v))
        row["errors"][key] = energy(y[..., active].to("cuda", torch.float64) - target)
        row["source_sha256"][key] = checkpoint.state_sha256(dict(zip(ROLES, y, strict=True)))
    metrics.validate_measurement(row)
    return row


def native_worker(path, digest, wave_sha):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or torch.cuda.is_available():
        raise RuntimeError("Use a CUDA-hidden ONNX worker")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    p = read(path)
    validate(p, digest, path, check_files=False)
    dry = native.read_audio(sys.stdin.buffer, (2, WIDTH))
    if native.digest(dry) != wave_sha:
        raise ValueError("Unexpected input waveform")
    with native.session(p) as host:
        def perform(waves):
            items = []
            for x in waves:
                allowed(p)
                items.append(native.playback.stream(host, x))
            return items

        outputs = method.views(dry, perform)
    allowed(p)
    native.write_audio(sys.stdout.buffer, np.stack([outputs[k] for k in SYSTEMS]))


def paired(path, digest, wave, reference):
    command = [sys.executable, "-Bu", "-m", "stemgenrt.offset_polarity_evaluation", "native",
               "--plan", str(path), "--sha256", digest, "--input-hash", native.digest(wave)]
    result = subprocess.run(command, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
                            input=wave.tobytes(), stdout=subprocess.PIPE, check=True)
    if len(result.stdout) != 4 * math.prod(OUTPUT):
        raise ArithmeticError("Incomplete native comparison")
    host = np.frombuffer(result.stdout, dtype=np.float32).reshape(OUTPUT)
    report = {}
    for name, data in zip(SYSTEMS, host, strict=True):
        method.checked_render(wave, lambda _, value=data: value)
        report[name] = prior.compare(data, reference[name])
    return report


def summarize_native(values):
    expected = {f"{i:03d}/{kind}" for i in RULE["native_cases"] for kind in RULE["native_inputs"]}
    if set(values) != expected or any(set(case) != set(SYSTEMS) for case in values.values()):
        raise ValueError("Incomplete native comparison")
    totals = {}
    for name in SYSTEMS:
        records = [view[name] for view in values.values()]
        size = 4 * 2 * WIDTH
        for r in records:
            if (type(r["samples"]) is not int or r["samples"] != size
                    or type(r["outside"]) is not int or not 0 <= r["outside"] <= size
                    or type(r["peak"]) not in (float, int) or not math.isfinite(r["peak"]) or r["peak"] < 0.
                    or (r["outside"] and r["peak"] <= RULE["absolute"])
                    or not all(metrics.valid_hash(r[k]) for k in ("native_sha256", "cuda_sha256"))):
                raise ValueError("Invalid playback counts")
        totals[name] = dict(samples=len(records)*size, outside=sum(z["outside"] for z in records),
                            peak=max(z["peak"] for z in records))
    if sum(t["samples"] for t in totals.values()) != RULE["native_values"]:
        raise ValueError("Missing native samples")
    return totals


def verify_native_history(current, history):
    """Require all 27 shared control measurements, including both waveform hashes."""
    keys = {f"{i:03d}/{k}" for i in prior.RULE["native_cases"] for k in prior.RULE["native_inputs"]}
    if (set(history["controls"]) != keys or not keys <= current.keys()
            or any(history["controls"][key][arm] != current[key][arm] for key in keys for arm in CONTROLS)):
        raise ArithmeticError("A previous native control changed")


@torch.inference_mode()
def run(path, digest, out):
    p = read(path)
    history = validate(p, digest, path)
    require_cuda(p)
    configure_gpu(p)
    (out/"excerpts").mkdir(parents=True, exist_ok=True)
    renderer = inputs.Renderer(p)
    actor = streams.Concurrent(renderer)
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
            require_cuda(p)
            old = reference_item(p, history, i)
            f = out / "excerpts" / f"{i:03d}.json"
            with record_lock(f.with_suffix(".lock")):
                if f.exists():
                    raise FileExistsError("Start with an unscored training panel")
                media = renderer.material(item)
                results = {}
                for kind in KINDS:
                    require_cuda(p)
                    poll()
                    wave, truth = prior.physical(media, kind)
                    dry = wave.numpy()
                    output = method.views(dry, actor.render_many)
                    results[kind] = measurement(wave, truth, output)
                    match_history(results[kind], old["views"][kind])
                    if i in RULE["native_cases"] and kind in RULE["native_inputs"]:
                        tasks[f"{i:03d}/{kind}"] = pool.submit(paired, path, digest, dry, output)
                    del wave, truth, dry, output
                value = dict(plan_sha256=digest, index=i, views=results, device="cuda:0", optimizer_updates=0,
                             historical_sha256=history["files"][f"{i:03d}.json"],
                             distinct_model_renders=RULE["unique_renders"] * len(KINDS))
                save(f, value)
                cases.append(results)
                files[f.name] = sha(f)
            print(datetime.now(timezone.utc).isoformat(), i+1, "of", len(p["clips"]), flush=True)
        poll(True)
    require_cuda(p)
    torch.cuda.synchronize()
    verification = summarize_native(comparisons)
    verify_native_history(comparisons, history)
    domains = metrics.summarize(p["clips"], cases)
    numerical = all(t["outside"] == RULE["allowed_exceptions"] for t in verification.values())
    approved = numerical and all(v["passed"] for v in domains.values())
    report = dict(plan_sha256=digest, files=files, controls=comparisons, native=verification,
                  domains=domains, passed_pilot=approved, physical_inputs=len(cases)*len(KINDS),
                  matched_predictions=len(cases)*len(KINDS)*len(CONTROLS), exact_residual=True,
                  stream_counters=actor.counters(), optimizer_updates=0, analytic_fits=0, deployment_qualified=False)
    if report["physical_inputs"] != RULE["physical_inputs"] or report["matched_predictions"] != RULE["matched_predictions"]:
        raise ArithmeticError("Incomplete control or recording schedule")
    require_cuda(p)
    if (out / "result.json").exists():
        raise FileExistsError("Refusing to replace a completed comparison")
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
