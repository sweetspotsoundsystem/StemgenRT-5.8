"""Full-length comparison of bounded rounding against both earlier accepted outputs."""
import argparse
from datetime import datetime, timezone
import math
from pathlib import Path
import sys

import numpy as np
import torch

from . import bounded_sources as source
from .peer_readout_training import allowed, read, sha, record_lock, save
from .perpendicular_bass_training import require_cuda
from .rhythm_frozen import configure_gpu

playback, native, old = source.playback, source.native, source.prior
ARMS, WIDTH, RULE = playback.ARMS, playback.WIDTH, source.RULE
ROLES = ("drums", "bass", "vocals", "other")
CHUNK = 32768


def validate(plan, path, digest):
    if (sha(path) != digest or read(path) != plan or plan["schema"] != source.SCHEMA
            or plan["objective"] != RULE or plan["fit_device"] is not None or plan["score_device"] != "cuda"
            or any(type(plan[k]) is not int or plan[k] for k in ("optimizer_updates", "analytic_fits"))
            or plan["previous_rounding"]["sha256"] != source.PREVIOUS
            or plan["bounded_protocol"]["sha256"] != source.FROZEN
            or not plan["input_bindings"] or not plan["source_bindings"]
            or set(plan["input_bindings"]) & set(plan["source_bindings"])):
        raise ValueError("Changed bounded rounding comparison")
    allowed(plan)
    controls, refs = source.validate(plan["previous_rounding"]["path"], plan["bounded_protocol"]["path"])
    fields = ("training_runtime", "seed", "gpu_uuid", "assessments", "target_source", "models", "manifest",
              "peers", "native_graph", "reverse_endpoint", "whole_song_schedule", "teacher_gain",
              "prior_catalogue", "diagnostic", "allocation")
    if (any(plan[k] != controls[k] for k in fields)
            or not set(controls["stop_files"]) <= set(plan["stop_files"])
            or plan["observations"] != read(plan["bounded_protocol"]["path"])["observations"]):
        raise ValueError("Changed frozen controls")
    files = plan["input_bindings"] | plan["source_bindings"]
    if any(sha(f) != h for f, h in files.items()):
        raise ValueError("Changed research source or numerical reference")
    for record in (plan["previous_rounding"], plan["bounded_protocol"]):
        if plan["input_bindings"].get(record["path"]) != record["sha256"]:
            raise ValueError("Unbound rule or prior control")
    if not plan.get("identity_check_only"):
        record = plan["native_reference"]
        if plan["input_bindings"].get(record["path"]) != record["sha256"]:
            raise ValueError("Unbound native replay")
        check_reference(read(record["path"]), refs)
    return refs


def check_reference(header, refs):
    if (header["protocol_sha256"] != source.FROZEN or header["control_sha256"] != source.PREVIOUS
            or header["optimizer_updates"] or header["analytic_fits"] or header["device"] != "cpu"
            or len(header["items"]) != len(refs) or len(refs) != len(source.CASES)):
        raise ValueError("Wrong native references")
    for i, (entry, (reference, _, previous)) in enumerate(zip(header["items"], refs, strict=True)):
        source.check_receipt(entry, i, "native", reference, previous)
    if sum(e["transport"]["bytes"] for e in header["items"]) != header["bytes"]:
        raise ValueError("Mismatched native byte count")


def masks(bank, left, right):
    """Expand just the current slice, including corrections in the final partial block."""
    if left % WIDTH or not 0 <= left < right <= bank["inward"].shape[-1]:
        raise ValueError("Expected a slice beginning on a whole block")
    base = bank["inward"][..., left:right]
    at = bank["indices"]
    lo, hi = np.searchsorted(at, [left//WIDTH, math.ceil(right/WIDTH)])
    values = {"inward": base}
    for key in ARMS[1:]:
        value = base.copy()
        for j in range(lo, hi):
            start = int(at[j]) * WIDTH-left
            width = min(WIDTH, right-left-start)
            value[..., start:start+width] = bank[key][j, ..., :width]
        values[key] = value
    return values


def compare(host, gpu):
    """Count the sixteen possible tolerance outcomes by output source and position."""
    n = host["inward"].shape[-1]
    if gpu["inward"].shape != host["inward"].shape or n <= 0:
        raise ValueError("Inconsistent recording lengths")
    counts = np.zeros((4, 16), dtype=np.int64)
    peaks = {key: 0. for key in ARMS}
    positions = {key: dict(first=None, last=None) for key in ARMS}
    for offset in range(0, n, CHUNK):
        end = min(n, offset+CHUNK)
        a, b = (masks(bank, offset, end) for bank in (host, gpu))
        flags = np.zeros((4, 2, end-offset), dtype=np.uint8)
        for bit, key in enumerate(ARMS):
            hit, error = old.audit.disagreement(a[key], b[key])
            flags |= hit.astype(np.uint8) << bit
            peaks[key] = max(peaks[key], float(error.max()))
            t = np.flatnonzero(hit.any((0, 1)))
            if t.size:
                if positions[key]["first"] is None:
                    positions[key]["first"] = offset+int(t[0])
                positions[key]["last"] = offset+int(t[-1])
        for j, row in enumerate(flags):
            counts[j] += np.bincount(row.ravel(), minlength=16)
    if not np.all(counts.sum(1) == 2*n):
        raise ArithmeticError("Incomplete playback coverage")
    codes = np.arange(16)
    comparison = {}
    effects = {}
    old_failure = (codes & 2) != 0
    for bit, key in enumerate(ARMS):
        state = (codes & (1 << bit)) != 0
        comparison[key] = dict(samples=n*8, peak=peaks[key], outside=int(counts[:, state].sum()))
        effects[key] = dict(retained=int(counts[:, state & old_failure].sum()),
                            added=int(counts[:, state & ~old_failure].sum()),
                            removed=int(counts[:, ~state & old_failure].sum()))
    return dict(comparison=comparison, positions=positions, relative_to_repaired=effects, by_stem=counts.tolist())


def authenticate(dry, bank, receipt, truth):
    if (receipt["transport"] != playback.descriptor(bank) or receipt["input_sha256"] != native.digest(dry)):
        raise ValueError("Unverified waveform bank")
    scores = {}
    for key in ARMS:
        wave = playback.expand(bank, key)
        old.audit.checked(dry, wave)
        if native.stereo(wave) != receipt["outputs"][key]["hashes"]:
            raise ArithmeticError("A whole waveform changed on expansion")
        scores[key] = old.errors(wave, truth)
        del wave
    return scores


def decision(rows):
    if (len(rows) != len(source.CASES) or [q["index"] for q in rows] != list(range(len(source.CASES)))
            or [q["comparison"]["inward"]["outside"] for q in rows] != list(source.OUTSIDE)
            or [q["comparison"]["repaired"]["outside"] for q in rows[:4]] != RULE["prior_repaired"]):
        raise ValueError("Missing a recording or an original numerical control")
    totals = {}
    for key in ARMS:
        samples = sum(r["comparison"][key]["samples"] for r in rows)
        if samples != RULE["original_values"]:
            raise ArithmeticError("Changed comparison length")
        totals[key] = dict(samples=samples, outside=sum(r["comparison"][key]["outside"] for r in rows),
                           peak=max(r["comparison"][key]["peak"] for r in rows),
                           added=sum(r["relative_to_repaired"][key]["added"] for r in rows),
                           removed=sum(r["relative_to_repaired"][key]["removed"] for r in rows))
    def passed(key):
        t = totals[key]
        return bool(t["outside"] == t["added"] == 0 and t["removed"] > 0)
    return dict(totals=totals, numerical_pass=passed(RULE["primary"]), repeat_pass=passed("repeat"))


def evaluate(plan, refs, index, actor, weights, host, receipt):
    require_cuda(plan)
    reference, target, previous = refs[index]
    label, kind = source.CASES[index]
    media = old.full.material(plan, label, plan["assessments"][label]["songs"][0], actor.source)
    wave, truth = old.full.physical(media, kind)
    dry = np.ascontiguousarray(wave.numpy())
    del media, wave
    if native.digest(dry) != reference["input_sha256"]:
        raise ArithmeticError("Incorrect physical input")
    scores = {"native": authenticate(dry, host, receipt, truth)}
    require_cuda(plan)
    values = old.trace.gpu_values(actor, dry, weights, target)
    controls = {key: values[key] for key in old.REPLAY}
    del values
    gpu, check = source.measure(dry, controls, "cuda", index, refs)
    del controls
    scores["cuda"] = authenticate(dry, gpu, check, truth)
    compared = compare(host, gpu)
    comparisons = compared["comparison"]
    if (comparisons["inward"] != reference["comparison"]["inward"]
            or not np.allclose(scores["cuda"]["inward"], target["errors"]["inward"], rtol=1.e-10, atol=1.e-12)):
        raise ArithmeticError("Earlier four-pass evaluation changed")
    if previous is not None:
        for key in ("inward", "repaired"):
            if (comparisons[key] != previous["comparison"][key]
                    or any(scores[side][key] != previous["errors"][side][key] for side in scores)):
                raise ArithmeticError("Earlier paired comparison no longer matches")
    require_cuda(plan)
    return dict(index=index, panel=label, kind=kind, frames=dry.shape[-1], input_sha256=reference["input_sha256"],
                native=receipt, cuda=check, errors=scores, analytic_fits=0, optimizer_updates=0,
                device="cuda:0", **compared)


@torch.inference_mode()
def run(path, digest, out):
    plan = read(path)
    refs = validate(plan, path, digest)
    require_cuda(plan)
    configure_gpu(plan)
    header = read(plan["native_reference"]["path"])
    check_reference(header, refs)
    actor = old.trace.ObservedOrigins(old.full.direction.Renderer(plan))
    weights = old.full.load_weights(plan)
    out.mkdir(parents=True, exist_ok=True)
    files, rows = {}, []
    for i, receipt in enumerate(header["items"]):
        require_cuda(plan)
        part = out/f"recording-{i}.json"
        with record_lock(part.with_suffix(".lock")):
            if part.exists():
                raise FileExistsError("Study cannot overwrite a complete recording")
            host = source.receive(sys.stdin.buffer, receipt["transport"])
            item = evaluate(plan, refs, i, actor, weights, host, receipt)
            del host
            row = dict(plan_sha256=digest, **item)
            save(part, row)
            files[part.name] = sha(part)
            rows.append(row)
            print(datetime.now(timezone.utc).isoformat(), i, row["panel"], row["kind"],
                  [row["comparison"][k]["outside"] for k in ARMS], flush=True)
    if sys.stdin.buffer.read(1):
        raise ValueError("Unexpected trailing native data")
    require_cuda(plan)
    torch.cuda.synchronize()
    assessment = decision(rows)
    report = dict(plan_sha256=digest, files=files, counters=actor.counters(), optimizer_updates=0,
                  analytic_fits=0, deployment_qualified=False, physical_inputs=len(rows),
                  primary=RULE["primary"], **assessment)
    if (out/"result.json").exists():
        raise FileExistsError("Refusing to replace completed evidence")
    require_cuda(plan)
    save(out/"result.json", report)
    print(assessment, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.plan.resolve(), args.sha256, args.output)


if __name__ == "__main__":
    main()
