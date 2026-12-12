"""Repeat the fixed native protection challenge without keeping any recording on disk.

Native playback produces the scored float32 regions in catalogue order. A separate
CUDA process consumes the regions in that order, checks them against the independently
archived waveforms and repeats the original full-context inference. The caller can
hold this finite stream in memory while a different recording is using the GPU.
"""
import argparse
import hashlib
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch

from . import fresh_protection_challenge as original
from .peer_readout_training import allowed, read, record_lock, save, sha

SCHEMA = "paired-protection-playback-v1"
KINDS = original.phrase.KINDS
WIDTH = original.STOP - original.START
SHAPE = (4, 2, WIDTH)
SAMPLES = math.prod(SHAPE)
SIZE = SAMPLES * np.dtype("<f4").itemsize
ARM_BLOCK = {"short": 1024, "long": 65536}
KEYS = tuple(f"{g}/{i:03}/{k}.json" for g in original.GROUPS for i in range(3) for k in KINDS)


def bound_record(entry):
    if sha(entry["path"]) != entry["sha256"]:
        raise ValueError("Changed reference report")
    return read(entry["path"])


def validate(plan, digest):
    if sha(plan) != digest:
        raise ValueError("Changed replay plan")
    p = read(plan)
    allowed(p)
    if (p["schema"] != SCHEMA or p["optimizer_updates"] != 0 or p["analytic_fits"] != 0
            or p["score_device"] != "cuda" or p["fit_device"] is not None):
        raise ValueError("Only fixed, unfitted CUDA comparisons are supported")
    for f, value in (p["input_bindings"] | p["source_bindings"]).items():
        if sha(f) != value:
            raise ValueError("Changed study input")
    old = bound_record(p["numerical_plan"])
    parent = bound_record(old["source_plan"])
    if (old["schema"] != "fresh-native-protection-comparison-v1" or old["optimizer_updates"] != 0
            or old["analytic_fits"] != 0 or old["native_runtime"] != "CPUExecutionProvider"
            or old["gpu_uuid"] != p["gpu_uuid"] or parent["gpu_uuid"] != p["gpu_uuid"]
            or old["seed"] != p["seed"] or p["seed"] != 20261593
            or old["rule_sha256"] != p["rule_sha256"] or p["preview"]):
        raise ValueError("Wrong experiment or runtime")
    if not set(old["stop_files"]).issubset(p["stop_files"]):
        raise ValueError("Missing stop request path")
    for file, value in (old["source_bindings"] | old["input_bindings"]).items():
        if p["input_bindings"].get(file) != value:
            raise ValueError("Missing original dependency")
    held = bound_record(old["addresses"])["held"]
    if (set(held) != set(original.GROUPS) or any(len(v) != 3 for v in held.values())
            or len({s["artist"] for items in held.values() for s in items}) != 9
            or set(p["native_files"]) != set(KEYS)):
        raise ValueError("Incomplete challenge")
    return p, parent, held


def reference(p, key, item):
    entry = p["native_files"][key]
    row = bound_record(entry)
    group, _, name = key.split("/")
    expected = dict(group=group, kind=Path(name).stem, mode="native",
                    artist=item["artist"], offset=item["challenge_offset"],
                    plan_sha256=p["numerical_plan"]["sha256"])
    if (row != expected | {"native": row["native"]}
            or row["native"]["frames"] != WIDTH
            or p["input_bindings"].get(entry["path"]) != entry["sha256"]):
        raise ValueError("Mismatched archived performance")
    return row["native"]


def pack(view, ref):
    if set(view) != set(original.ARMS):
        raise ValueError("Missing reference waveform")
    parts = []
    for arm in original.ARMS:
        y = view[arm]
        if y.shape != SHAPE or y.dtype != np.float32:
            raise ValueError("Expected four stereo float32 stems")
        b = y.astype("<f4", copy=False).tobytes(order="C")
        if not np.isfinite(y).all() or hashlib.sha256(b).hexdigest() != ref["arms"][arm]["hash"]:
            raise ArithmeticError("Changed native waveform")
        parts.append(b)
    return tuple(parts)


def receive(source, ref):
    view = {}
    for arm in original.ARMS:
        b = source.read(SIZE)
        if len(b) != SIZE:
            raise EOFError("Truncated reference waveform")
        if hashlib.sha256(b).hexdigest() != ref["arms"][arm]["hash"]:
            raise ArithmeticError("Native reference stream changed order or contents")
        y = np.frombuffer(b, dtype="<f4").reshape(SHAPE)
        if not np.isfinite(y).all():
            raise ArithmeticError("Invalid native sample")
        view[arm] = y
    return view


def cases(p, parent, held, group):
    manifest = parent["manifest"]
    tracks = {}
    if group == "studio":
        items = original.data.load_manifest(manifest["path"], expected_sha256=manifest["sha256"],
                                            verify_audio_hashes=False).tracks
        tracks = {t.track_id: t for t in items}
    seen = set()
    for index, item in enumerate(held[group]):
        allowed(p)
        material = original.material(parent, tracks, group, item, seen)
        for expected, sample in zip(KINDS, original.phrase.waveforms(material), strict=True):
            allowed(p)
            kind, wave, truth = sample
            if kind != expected or wave.shape != (2, original.SIZE) or truth.shape != (4, 2, original.SIZE):
                raise ValueError("Unexpected audio alignment")
            key = f"{group}/{index:03}/{kind}.json"
            ref = reference(p, key, item)
            dry = wave[:, original.START:original.STOP].numpy()
            target = truth[..., original.START:original.STOP].double().numpy()
            if original.waveform_hash(dry) != ref["dry_sha256"]:
                raise ArithmeticError("Physical input changed")
            yield key, wave, dry, target, ref
        del material


def weights(parent):
    e = parent["reverse_endpoint"]
    return original.load_weights(e["path"], e["sha256"], e["plan_sha256"], "reverse")


@torch.inference_mode()
def native(p, parent, held, group):
    """Yield checked regions, one per isolated physical input. Requires a hidden GPU."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or torch.cuda.is_available():
        raise RuntimeError("Native comparison uses CPU ONNX only")
    if group not in original.GROUPS:
        raise ValueError("Unknown catalogue")
    source = read(parent["target_source"]["plan"])["continued_source"]
    graph = parent["native_graph"]
    coeff = weights(parent)
    with original.joint.streaming_session(
            source["plan"], source["plan_sha256"], source["checkpoint"], source["checkpoint_sha256"],
            source["arm"], graph["path"], graph["sha256"], refine_roundoff=True) as host:
        for key, wave, dry, target, ref in cases(p, parent, held, group):
            full, proofs = original.host_outputs(wave, host, coeff)
            original.check_proofs(wave.numpy(), full, proofs)
            view = {k: v[..., original.START:original.STOP] for k, v in full.items()}
            if original.measurements(dry, target, view, proofs) != ref:
                raise ArithmeticError("Archived native replay changed")
            yield key, pack(view, ref)
            del full, view


def identity(p, digest, key):
    return dict(plan_sha256=digest, key=key, device="cuda:0", optimizer_updates=0,
                native_reference_sha256=p["native_files"][key]["sha256"],
                native_replayed=True, exact_residual=True)


def validate_result(value, expected, ref):
    if any(value.get(k) != x for k, x in expected.items()):
        raise ValueError("Mismatched recovered recording")
    m = value["cuda"]
    if (m["frames"] != WIDTH or m["dry_sha256"] != ref["dry_sha256"]
            or m["mix_energy"] != ref["mix_energy"] or m["target_energy"] != ref["target_energy"]
            or set(value["compare"]) != set(original.ARMS) or set(m["arms"]) != set(original.ARMS)):
        raise ValueError("Reference input or arm changed")
    for arm in original.ARMS:
        comparison = value["compare"][arm]
        if (comparison["samples"] != SAMPLES or type(comparison["outside"]) is not int
                or not 0 <= comparison["outside"] <= SAMPLES or comparison["maximum"] < 0.
                or not math.isfinite(comparison["maximum"])
                or (comparison["outside"] and comparison["maximum"] <= 2e-5)):
            raise ValueError("Incomplete sample comparison")
        item = m["arms"][arm]
        if (len(bytes.fromhex(item["hash"])) != 32 or len(item["errors"]) != 4
                or not all(math.isfinite(x) and x >= 0. for x in item["errors"])):
            raise ValueError("Invalid output evidence")
    for arm, width in ARM_BLOCK.items():
        for metrics, size in ((m, WIDTH), (ref, original.SIZE)):
            cert = metrics["certificates"][arm]
            n = size // width
            if (cert["violations"] != 0 or cert["blocks"] != n or cert["source_inequalities"] != 8*n
                    or not 0 <= cert["changed_blocks"] <= n):
                raise ValueError("Invalid protection certificate")
    return value


def cuda_ready(p, parent):
    allowed(p)
    if (not p["gpu_uuid"] or os.environ.get("CUDA_VISIBLE_DEVICES") != p["gpu_uuid"]
            or not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise RuntimeError("The registered CUDA device is unavailable")
    original.configure(p["seed"], "cuda")
    if original.runtime("cuda") != parent["training_runtime"]:
        raise RuntimeError("CUDA runtime changed")


@torch.inference_mode()
def paired(p, parent, held, digest, source, output):
    cuda_ready(p, parent)
    renderer = original.direction.Renderer(parent)
    coeff = torch.from_numpy(weights(parent)).to("cuda")
    files = {}
    for group in original.GROUPS:
        for key, wave, dry, target, ref in cases(p, parent, held, group):
            local = receive(source, ref)
            if original.measurements(dry, target, local, ref["certificates"]) != ref:
                raise ArithmeticError("Transferred reference measurements changed")
            for arm, width in ARM_BLOCK.items():
                if original.certified(dry, local["released"], local[arm], width) != (WIDTH // width)*8:
                    raise ArithmeticError("Transferred samples failed protection")
            path = output / key
            expected = identity(p, digest, key)
            if not path.exists():
                gpu, proofs = original.cuda_outputs(wave, renderer, coeff)
                original.check_proofs(dry, gpu, proofs)
                row = expected | dict(cuda=original.measurements(dry, target, gpu, proofs),
                                      compare=original.compare(local, gpu))
                validate_result(row, expected, ref)
                allowed(p)
                path.parent.mkdir(parents=True, exist_ok=True)
                save(path, row)
            row = validate_result(read(path), expected, ref)
            files[key] = sha(path)
            print(key, {k:v["outside"] for k,v in row["compare"].items()}, flush=True)
    if source.read(1) or list(files) != list(KEYS):
        raise ValueError("Unconsumed reference or missing recording")
    return files


def check_change(m, kind):
    """Retain the old eligibility floor. Silent material cannot support an SDR change."""
    energy = m["mix_energy"]
    roles = ("drums", "bass", "vocals", "other")
    if kind != "natural":
        i = roles.index(kind.split("_")[0])
        before = m["arms"]["released"]["errors"][i]
        if any(m["arms"][k]["errors"][i] > before + 1e-12*max(1., before) for k in ARM_BLOCK):
            raise ArithmeticError("An isolation or absence error increased")
        return {}
    if energy <= 1e-8 or any(value < 1e-5*energy for value in m["target_energy"]):
        return {}
    floor = max(1e-24, 1e-8*energy)
    gains = {}
    for a, b in (("raw","released"), ("long","released"), ("short","released"), ("long","short")):
        left, right = (m["arms"][k]["errors"] for k in (a, b))
        values = [10*math.log10((y+floor)/(x+floor)) for x,y in zip(left,right,strict=True)]
        gains[a+"_vs_"+b] = math.fsum(values) / 4
    return gains


def report(p, digest, held, output, files):
    if list(files) != list(KEYS):
        raise ValueError("Incomplete measurement order")
    counts = {k: dict(samples=0, outside=0, peak=0.) for k in original.ARMS}
    by_group = {g: {} for g in original.GROUPS}
    for key in KEYS:
        group, index, _ = key.split("/")
        ref = reference(p, key, held[group][int(index)])
        path = output / key
        if sha(path) != files[key]:
            raise ArithmeticError("Changed stored measurement")
        row = validate_result(read(path), identity(p, digest, key), ref)
        for device, data in (("native", ref), ("cuda", row["cuda"])):
            for name, value in check_change(data, path.stem).items():
                by_group[group].setdefault(device+"/"+name, []).append(value)
        for arm, v in row["compare"].items():
            t = counts[arm]
            t["samples"] += v["samples"]
            t["outside"] += v["outside"]
            t["peak"] = max(t["peak"], v["maximum"])
    qualified = all(row["outside"] == 0 for row in counts.values())
    gains = {g: {k: dict(artists=len(v), mean=math.fsum(v)/len(v)) for k,v in tables.items()}
             for g,tables in by_group.items()}
    return dict(plan_sha256=digest, files=files, physical_inputs=len(files), comparison=counts,
                descriptive_four_stem_db=gains, within_tolerance=qualified, optimizer_updates=0,
                analytic_fits=0, deployment_qualified=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    p, parent, held = validate(args.plan, args.sha256)
    args.output.mkdir(exist_ok=True, parents=True)
    with record_lock(args.output / "run.lock"):
        files = paired(p, parent, held, args.sha256, sys.stdin.buffer, args.output)
        result = report(p, args.sha256, held, args.output, files)
        allowed(p)
        target = args.output / "result.json"
        if target.exists():
            if result != read(target):
                raise ArithmeticError("Changed aggregate")
        else:
            save(target, result)


if __name__ == "__main__":
    main()
