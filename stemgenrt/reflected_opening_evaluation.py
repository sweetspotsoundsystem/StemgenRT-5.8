"""Evaluate an opening-only history against four archived starts and three new controls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import math
from pathlib import Path

import numpy as np
import torch

from . import leading_silence_evaluation as previous
from . import reflected_opening_metrics as metrics
from .peer_readout_training import allowed, read, save, sha, record_lock
from .perpendicular_bass_training import require_cuda
from .rhythm_frozen import configure_gpu

warm, lead, RULE = metrics.warm, metrics.lead, metrics.RULE
pilot, native = previous.pilot, previous.native


def validate(plan, path, digest):
    if (read(path) != plan or sha(path) != digest or plan["schema"] != metrics.SCHEMA
            or plan["objective"] != RULE or plan["fit_device"] is not None or plan["score_device"] != "cuda"
            or any(type(plan[k]) is not int or plan[k] for k in ("optimizer_updates", "analytic_fits"))
            or plan["silence_plan"]["sha256"] != metrics.PREVIOUS
            or plan["silence_result"]["sha256"] != metrics.RESULT
            or plan["reflected_protocol"]["sha256"] != metrics.PROTOCOL
            or not plan["input_bindings"] or not plan["source_bindings"]
            or set(plan["input_bindings"]) & set(plan["source_bindings"])):
        raise ValueError("Changed reflected opening study")
    allowed(plan)
    for key in ("silence_plan", "silence_result", "silence_proof", "reflected_protocol"):
        record = plan[key]
        if plan["input_bindings"].get(record["path"]) != record["sha256"]:
            raise ValueError("Unbound earlier evidence")
    if any(sha(k) != v for k,v in (plan["input_bindings"] | plan["source_bindings"]).items()):
        raise ValueError("Changed source or input")
    original = pilot.bound(plan["silence_plan"])
    previous.validate(original, Path(plan["silence_plan"]["path"]), metrics.PREVIOUS)
    spec = pilot.bound(plan["reflected_protocol"])
    fields = ("clips", "training_runtime", "gpu_uuid", "target_source", "commercial_training", "teacher_gain",
              "models", "manifest", "peers", "shrinkage", "vocal_stream_block_samples", "refine_vocal_roundoff",
              "native_graph", "history", "original_plan", "comparison_plan", "allocation")
    if (spec["rule"] != RULE or spec["original_criteria"] != previous.RULE or spec["new_openings_scored"] != 0
            or spec["training"] is not False or any(sha(f) != v for f, v in spec["inputs"].items())
            or not set(original["stop_files"]) <= set(plan["stop_files"]) or any(plan[k] != original[k] for k in fields)):
        raise ValueError("Changed separator, decisions or observation schedule")
    evidence = pilot.bound(plan["silence_proof"])
    results = pilot.bound(plan["silence_result"])
    if (evidence["plan_sha256"] != metrics.PREVIOUS or results["plan_sha256"] != metrics.PREVIOUS
            or evidence["result_sha256"] != metrics.RESULT or evidence["outside"] != RULE["known_exceptions"]
            or evidence["comparison_samples"] != 37945344 or evidence["checked_statistics"] != 714
            or results["passed_pilot"] or not results["exact_residual"] or evidence["passed_pilot"]
            or results["optimizer_updates"] or results["analytic_fits"] or results["deployment_qualified"]
            or results["physical_inputs"] != RULE["physical_inputs"]
            or set(results["files"]) != {f"{j:03d}.json" for j in range(140)}
            or {k:r["outside"] for k,r in results["paired"].items() if r["outside"]}
               != {RULE["known_failure"]:RULE["known_exceptions"]}):
        raise ValueError("Wrong historical comparison")
    return results


def earlier(plan, reference, index):
    path = Path(plan["silence_result"]["path"]).parent/"excerpts"/f"{index:03d}.json"
    checksum = reference["files"][path.name]
    if plan["input_bindings"].get(str(path)) != checksum:
        raise ValueError("Unbound excerpt control")
    record = pilot.bound(dict(path=str(path), sha256=checksum))
    if (record["index"] != index or record["plan_sha256"] != metrics.PREVIOUS
            or record["device"] != "cuda:0" or record["optimizer_updates"] or record["analytic_fits"]
            or set(record["views"]) != set(metrics.KINDS)):
        raise ValueError("Wrong excerpt")
    return record["views"]


def matched_history(row, prior):
    for key in ("common_sha256", "initial_zeros", "original_control_sha256", "silence_peak"):
        if row[key] != prior[key]:
            raise ArithmeticError("An earlier waveform or interval boundary changed")
    if (any(view[k] is not True for view in (row, prior) for k in ("exact_residual", "same_suffix"))
            or set(row["prefix"]) != set(warm.SYSTEMS)
            or set(row["intervals"]) != set(lead.INTERVALS)):
        raise ValueError("Incomplete alignment or residual")
    for name in warm.CONTROLS:
        if row["prefix"][name] != prior["prefix"][name]:
            raise ArithmeticError("An original control changed")
    for when, scores in row["intervals"].items():
        old = prior["intervals"][when]
        if (any(old[k] != scores[k] for k in ("frames", "mix_energy", "target_energy"))
                or any(old["errors"][k] != scores["errors"][k] for k in warm.CONTROLS)):
            raise ArithmeticError("An earlier score changed")
    return len(warm.CONTROLS)


def measure(plan, kind, inputs, outputs, truth, prior):
    require_cuda(plan)
    if (tuple(outputs) != warm.SYSTEMS or truth.shape != (4,2,lead.WIDTH)
            or truth.dtype != torch.float32 or truth.device.type != "cpu"):
        raise ValueError("Unexpected target or incomplete playback")
    warm.check_inputs(inputs)
    common = inputs["restart"]
    tails = {}
    prefix = {}
    for name, y in outputs.items():
        x = inputs[name]
        tails[name] = torch.from_numpy(warm.checked_render(x, lambda _, v=y: v)[..., -lead.TAIL:])
        start = x[:, :warm.LENGTHS[name]]
        prefix[name] = dict(input_sha256=native.digest(start), energy=float(np.square(start.astype("d")).sum()),
                            output_sha256=native.digest(y))
    source = dict(zip(metrics.ROLES, torch.from_numpy(outputs["recorded"]), strict=True))
    row = dict(common_sha256=native.digest(common), initial_zeros=lead.leading_frames(common), prefix=prefix,
               original_control_sha256=pilot.checkpoint.state_sha256(source),
               silence_peak=float(np.abs(outputs["silence"][..., :lead.PREFIX]).max()),
               exact_residual=True, same_suffix=True, intervals={})
    dry = torch.from_numpy(common)
    for when, (a,b) in lead.INTERVALS.items():
        y = truth[..., lead.ORIGIN+a:lead.ORIGIN+b].to("cuda",torch.float64)
        mix = dry[..., a:b].to("cuda")
        errors = {k:previous.energy(v[..., a:b].to("cuda",torch.float64)-y) for k,v in tails.items()}
        scores = dict(frames=b-a, mix_energy=previous.energy(mix), target_energy=previous.energy(y), errors=errors)
        metrics.validate(scores, kind, when)
        row["intervals"][when] = scores
    return row, matched_history(row, prior)


def native_summary(paired, cases, controls):
    """Keep the known retained-silence failure visible and separate from the replacement."""
    expected = {f"{i:03d}/{kind}/{name}":(i,kind,name) for i in RULE["native_clips"]
                for kind in RULE["native_kinds"] for name in RULE["native_systems"]}
    before = {key for key, (_,_,arm) in expected.items() if arm != "mirror"}
    if (set(paired) != set(expected) or set(controls) != before or len(before) != RULE["matched_native"]
            or any(paired[k] != controls[k] for k in before)):
        raise ArithmeticError("Native control missing or changed")
    by_arm = {}
    for key, (i,kind,name) in expected.items():
        row = paired[key]
        if (row["samples"] != 8*(warm.LENGTHS[name]+lead.TAIL)
                or type(row["outside"]) is not int or not 0 <= row["outside"] <= row["samples"]
                or not math.isfinite(row["peak"]) or row["peak"] < 0.
                or (row["outside"] and row["peak"] <= RULE["absolute"])
                or row["cuda_sha256"] != cases[i][kind]["prefix"][name]["output_sha256"]
                or any(len(bytes.fromhex(row[k])) != 32 for k in ("cuda_sha256","native_sha256"))):
            raise ValueError("Changed native comparison")
        arm = by_arm.setdefault(name, dict(samples=0, outside=0, peak=0., inputs=0))
        arm["inputs"] += 1
        arm["samples"] += row["samples"]
        arm["outside"] += row["outside"]
        arm["peak"] = max(arm["peak"],row["peak"])
    samples = sum(x["samples"] for x in by_arm.values())
    failed = {k:paired[k]["outside"] for k in before if paired[k]["outside"]}
    if (len(expected) != RULE["native_comparisons"] or samples != RULE["native_values"]
            or failed != {RULE["known_failure"]:RULE["known_exceptions"]}):
        raise ArithmeticError("Wrong number of native comparisons or known failures")
    total = sum(v["outside"] for v in by_arm.values())
    return dict(by_arm=by_arm, samples=samples, outside=total, matched=len(before),
                new_outside=by_arm["mirror"]["outside"], passed=total == RULE["known_exceptions"])


@torch.inference_mode()
def run(path, digest, out):
    plan = read(path)
    baseline = validate(plan, path, digest)
    require_cuda(plan)
    configure_gpu(plan)
    renderer = pilot.inputs.Renderer(plan)
    actor = pilot.streams.Concurrent(renderer)
    cases, files, paired, pending = [], {}, {}, {}
    matched = 0
    (out/"excerpts").mkdir(parents=True, exist_ok=True)
    if (out/"result.json").exists():
        raise FileExistsError("Existing opening study")

    def poll(wait=False):
        for name, job in list(pending.items()):
            if wait or job.done():
                allowed(plan)
                paired[name] = job.result()
                del pending[name]

    with ThreadPoolExecutor(max_workers=2) as pool:
        for i, item in enumerate(plan["clips"]):
            require_cuda(plan)
            prior = earlier(plan, baseline, i)
            file = out/"excerpts"/f"{i:03d}.json"
            with record_lock(file.with_suffix(".lock")):
                if file.exists():
                    raise FileExistsError("Existing excerpt")
                media = renderer.material(item)
                views = {}
                for kind in metrics.KINDS:
                    require_cuda(plan)
                    poll()
                    wave, truth = pilot.physical(media, kind)
                    inputs = warm.trials(wave.numpy())
                    outputs = warm.matched(inputs,actor.render_many)
                    views[kind], checks = measure(plan,kind,inputs,outputs,truth,prior[kind])
                    matched += checks
                    if i in RULE["native_clips"] and kind in RULE["native_kinds"]:
                        for key in RULE["native_systems"]:
                            pending[f"{i:03d}/{kind}/{key}"] = pool.submit(previous.native_trial, path, digest,
                                                                        inputs[key], outputs[key])
                    del inputs, outputs
                row = dict(index=i, plan_sha256=digest, device="cuda:0", optimizer_updates=0, analytic_fits=0,
                           historical_sha256=baseline["files"][file.name], views=views)
                save(file,row)
                files[file.name] = sha(file)
                cases.append(views)
            print(datetime.now(timezone.utc).isoformat(),i+1,"of",len(plan["clips"]),flush=True)
        poll(True)
    require_cuda(plan)
    torch.cuda.synchronize()
    native_result = native_summary(paired,cases,baseline["paired"])
    if matched != RULE["matched_predictions"]:
        raise ArithmeticError("Four unaltered histories are required for every physical input")
    domains = metrics.summarize(plan["clips"],cases)
    benefit = all(v["checks"]["opening"] for v in domains.values())
    advantage = all(v["reflection_advantage"] for v in domains.values())
    passed = native_result["passed"] and all(v["passed"] for v in domains.values())
    report = dict(plan_sha256=digest, files=files, paired=paired, native=native_result, domains=domains,
                  opening_benefit=benefit, reflection_advantage=advantage, passed_pilot=passed,
                  physical_inputs=len(cases)*len(metrics.KINDS), matched_predictions=matched, exact_residual=True,
                  stream_counters=actor.counters(), optimizer_updates=0, analytic_fits=0, deployment_qualified=False)
    require_cuda(plan)
    save(out/"result.json",report)
    print("Opening gain",benefit,"reflection advantage",advantage,"full screen",passed,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.plan.resolve(), args.sha256, args.output)


if __name__ == "__main__":
    main()
