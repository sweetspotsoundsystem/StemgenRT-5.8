"""Compare a second complete CUDA render to every sample of native playback."""
import math
from pathlib import Path

import numpy as np
import torch

from . import native_origin_replay as native
from . import offline_replay_evaluation as trial
from .peer_readout_training import read, sha

full = native.full
FIXTURE = "fixture"
ALL = (FIXTURE, *full.pilot.KINDS)


def reference(path, panel):
    """Use the same first artist, exact enrolled offset and fixed clip length."""
    doc = read(path)
    expected = 8 * ((native.LENGTHS[panel] + native.WIDTH - 1) // native.WIDTH)
    if (not doc["cpu_only"] or doc["fit_updates"] or set(doc["hashes"]) != set(full.ARMS)
            or doc["checks"] != dict(inward=expected, legacy=expected)
            or doc["source"] != sha(native.__file__) or doc.get("panel", "studio") != panel):
        raise ValueError("Invalid serial-to-parallel native reference")
    return doc


def comparison(dry, native_stems, calculated):
    """Use CUDA as the relative error reference, including at exact zeros."""
    rows = {}
    if set(native_stems) != set(full.ARMS) or set(calculated) != set(full.ARMS):
        raise ValueError("Incomplete fixture arms")
    for arm in full.ARMS:
        for value in (native_stems[arm], calculated[arm]):
            full.rate_shift_ensemble.checked_render(dry, lambda _, y=value: y)
        estimate = calculated[arm].astype(np.float64)
        delta = np.abs(native_stems[arm].astype(np.float64) - estimate)
        missed = int((delta > 2.e-5 + 2.e-4 * np.abs(estimate)).sum())
        rows[arm] = dict(peak=float(delta.max()), outside=missed, samples=int(delta.size))
    return rows


@torch.inference_mode()
def fixture(dry, estimates, weights, engine, ref):
    if native.digest(dry) != ref["fixture"]:
        raise ValueError("Different native fixture input")
    members = engine.members(dry)
    streams = list(full.slices(dry, *members, weights))
    cuda = {name: np.concatenate([y[name].cpu().numpy() for _, _, y, _ in streams], axis=-1)
            for name in full.ARMS}
    return comparison(dry, estimates, cuda)


@torch.inference_mode()
def whole(wave, truth, estimates, weights, engine, expected):
    """Recompute canonical reductions and both guards on the repeated CUDA passes."""
    waves = native.origins.origins(wave.numpy())
    outputs = engine.multi.render_many(waves)
    pairs = iter(zip(waves, outputs, strict=True))

    def serve(w):
        requested, y = next(pairs)
        if not np.array_equal(w, requested):
            raise ArithmeticError("Native comparison used the wrong origin")
        return y

    report, comparison = full.measure(wave, truth, serve, weights, native=estimates)
    if next(pairs, None) is not None:
        raise ValueError("Unused repeat render")
    trial.replay.matching(report, expected)
    return {arm: dict(peak=comparison["maximum"][arm], outside=comparison["outside"][arm],
                      samples=comparison["scalars_per_arm"]) for arm in full.ARMS}


def identity(plan, digest, panel, kind, scored, ref):
    parent = plan["whole_song_schedule"]
    item = plan["assessments"][panel]["songs"][0]
    entry = read(scored)
    if (kind not in ALL or entry["plan_sha256"] != parent["sha256"] or entry["item"] != item
            or entry["device"] != "cuda:0" or entry["endpoint_sha256"] != plan["reverse_endpoint"]["sha256"]
            or set(entry["views"]) != set(full.pilot.KINDS)):
        raise ValueError("Incorrect recording for native replay")
    frames = native.LENGTHS[panel] if kind == FIXTURE else entry["views"][kind]["frames"]
    if kind != FIXTURE:
        trial.check_stats(entry["views"][kind], frames)
    return dict(plan_sha256=digest, source_sha256=parent["sha256"], panel=panel, kind=kind,
                scored_sha256=sha(scored), reference_sha256=sha(ref), frames=frames, index=0,
                artist=item["artist"], device="cuda:0", native_device="cpu", optimizer_updates=0)


def validate(entry, expected, ref):
    """Reject stale records and missing samples. Retain genuine numerical failures."""
    if any(entry[k] != v for k, v in expected.items()):
        raise ValueError("Different native replay identity")
    n = expected["frames"]
    checks = 8 * ((n + native.WIDTH - 1) // native.WIDTH)
    if (n < 1 or entry["bounds"] != dict(inward=checks, legacy=checks)
            or not entry["exact_residual"] or not entry["repeat_matched"]
            or set(entry["comparison"]) != set(full.ARMS)
            or set(entry["native_sha256"]) != set(full.ARMS)
            or not math.isfinite(entry["seconds"]) or entry["seconds"] <= 0):
        raise ValueError("Missing native proof")
    for arm, row in entry["comparison"].items():
        if (row["samples"] != 8 * n or type(row["outside"]) is not int
                or not 0 <= row["outside"] <= row["samples"]
                or not math.isfinite(row["peak"]) or row["peak"] < 0):
            raise ValueError("Invalid sample comparison")
        if row["outside"] and row["peak"] <= 2.e-5:
            raise ValueError("Inconsistent tolerance failure")
        hashes = entry["native_sha256"][arm]
        if set(hashes) != set(full.pilot.ROLES) or any(len(bytes.fromhex(s)) != 32 for s in hashes.values()):
            raise ValueError("Missing native stereo evidence")
    if (expected["kind"] == FIXTURE and
            (entry["input_sha256"] != ref["fixture"] or entry["native_sha256"] != ref["hashes"])):
        raise ArithmeticError("Native fixture failed serial equivalence")
    if len(bytes.fromhex(entry["input_sha256"])) != 32:
        raise ValueError("Missing input digest")
    return entry


def check_repeat(path, record, plan):
    """Repeat the independent native timing run on the entire first studio mixture."""
    prior = read(path)
    if (sha(path) != plan["input_bindings"][str(path)]
            or not prior["cpu_only"] or prior["optimizer_updates"]
            or prior["plan_sha256"] != plan["replay"]["sha256"]
            or prior["registered"] != plan["whole_song_schedule"]["sha256"]
            or prior["source"] != sha(native.__file__)
            or record["panel"] != "studio" or record["kind"] != "natural"
            or prior["frames"] != record["frames"]
            or prior["input_sha256"] != record["input_sha256"]
            or prior["hashes"] != record["native_sha256"]
            or prior["checks"] != record["bounds"]):
        raise ArithmeticError("Native full-length replay changed")


def summary(p, digest, root, output):
    totals = {k: 0 for k in full.ARMS}
    peaks = {k: 0. for k in full.ARMS}
    views = samples = fixture_samples = bounds = fixture_bounds = 0
    files = {}
    for panel in full.PANELS:
        scored = root / panel / "000.json"
        path = Path(p["serial_references"][panel])
        if sha(path) != p["input_bindings"][str(path)]:
            raise ValueError("Changed native reference")
        ref = reference(path, panel)
        for kind in ALL:
            key = f"{panel}/{kind}.json"
            expected = identity(p, digest, panel, kind, scored, path)
            record = validate(read(output / key), expected, ref)
            if panel == "studio" and kind == "natural":
                check_repeat(p["objective"]["whole_reference"], record, p)
            if kind == FIXTURE:
                fixture_samples += 8 * expected["frames"]
                fixture_bounds += record["bounds"]["inward"]
            else:
                views += 1
                samples += 8 * expected["frames"]
                bounds += record["bounds"]["inward"]
            for arm, row in record["comparison"].items():
                totals[arm] += row["outside"]
                peaks[arm] = max(peaks[arm], row["peak"])
            files[key] = sha(output / key)
    return dict(views=views, clips=len(full.PANELS), complete_samples_per_arm=samples,
                clip_samples_per_arm=fixture_samples, complete_bounds_per_guard=bounds,
                clip_bounds_per_guard=fixture_bounds, outside=totals, maximum=peaks,
                exact_residual=True, within_tolerance=all(totals[a] == 0 for a in native.NATIVE),
                files=files)
