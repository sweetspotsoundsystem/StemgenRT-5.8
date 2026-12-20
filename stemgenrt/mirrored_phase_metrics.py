"""Training-panel statistics and fixed decision for the mirrored-phase ablation."""
from collections import defaultdict
import math

import numpy as np

from .mirrored_phase import ARMS, PRIMARY

SCHEMA = "mirrored-phase-evaluation-v1"
SEED = 20261212
ROLES = ("drums", "bass", "vocals", "other")
KINDS = ("natural",) + tuple(f"{s}_{v}" for s in ROLES for v in ("solo", "absent"))
METRICS = ("four_stems", *ROLES, *KINDS[1:])
SYSTEMS = (*ARMS, "inward")
PAIRS = ((PRIMARY, "released"), (PRIMARY, "equal"), ("equal", "released"),
         ("rotated", "original"), ("weighted", "released"), (PRIMARY, "rotated"),
         (PRIMARY, "weighted"), ("inward", "released"), (PRIMARY, "inward"),
         ("released", "original"))
RULE = dict(primary=PRIMARY, shifts=[43, 85], phase_turns=[1, -1], denominator=3,
            frames=153600, start=120832, stop=152576, separate_inputs=9, unique_renders=8,
            native_cases=[0, 64, 92], native_inputs=["natural", "vocals_solo", "vocals_absent"],
            paired_resamples=20000, seed=SEED, min_artists=20, gain_db=.010,
            phase_gain_db=.005, wins_fraction=.60, stem_floor_db=-.010,
            intervention_floor_db=-.030, intervention_min_db=-.50,
            absolute=2.e-5, relative=2.e-4, allowed_exceptions=0)
GROUPS = {"commercial_training": "commercial", "moisesdb_train": "studio", "musdb18hq_train": "studio"}


def clip_schedule(clips):
    """Validate the historical 140 training excerpts and fixed native comparison indices."""
    if len(clips) != 140:
        raise ValueError("Expected exactly 140 training excerpts")
    by_artist = defaultdict(list)
    for index, item in enumerate(clips):
        key = item["root"]
        if (key not in GROUPS or not item["artist"] or type(item["offset"]) is not int
                or not 0 <= item["offset"] <= item["frames"] - RULE["frames"]
                or not item.get("id") or "path" in item):
            raise ValueError("Invalid training-only excerpt")
        by_artist[item["artist"]].append(index)
    if len(by_artist) != 70:
        raise ValueError("Changed training artists")
    for i, indices in enumerate(by_artist.values()):
        if indices != [2*i, 2*i+1]:
            raise ValueError("Expected two adjacent training clips per artist")
        x, y = (clips[j] for j in indices)
        if x["root"] != y["root"] or (x["id"] == y["id"] and abs(x["offset"] - y["offset"]) < RULE["frames"]):
            raise ValueError("Changed artist split or overlapping excerpts")
    if [r["root"] for r in clips] != ["commercial_training"] * 64 + ["moisesdb_train"] * 28 + ["musdb18hq_train"] * 48:
        raise ValueError("Changed training collection order")
    return [(GROUPS[clips[v[0]]["root"]], tuple(v)) for v in by_artist.values()]


def validate_measurement(view):
    """Reject a missing intervention or arm even when its reference is inactive."""
    if (view["frames"] != RULE["stop"] - RULE["start"] or view["exact_residual"] is not True
            or set(view["errors"]) != set(SYSTEMS) or set(view["source_sha256"]) != set(SYSTEMS)):
        raise ValueError("Incomplete physical measurements")
    for value in view["source_sha256"].values():
        if len(value) != 64 or len(bytes.fromhex(value)) != 32:
            raise ValueError("Bad waveform hash")
    for powers in (view["target_energy"], *view["errors"].values()):
        if len(powers) != 4 or not all(math.isfinite(x) and x >= 0 for x in powers):
            raise ValueError("Expected four nonnegative energies")
    if not math.isfinite(view["mix_energy"]) or view["mix_energy"] < 0:
        raise ValueError("Invalid input energy")


def artist_scores(items, proposed, control):
    """Pool errors across the two excerpts first, then take the paired dB difference."""
    if len(items) != 2 or any(set(row) != set(KINDS) for row in items):
        raise ValueError("Two complete nine-view excerpts required")
    def delta(name, index):
        group = [r[name] for r in items]
        mix = math.fsum(entry["mix_energy"] for entry in group)
        truth = math.fsum(entry["target_energy"][index] for entry in group)
        if mix <= 1.e-8 or (not name.endswith("_absent") and truth < 1.e-5 * mix):
            return None
        floor = max(1.e-24, 1.e-8 * mix)
        def error(which):
            return math.fsum(entry["errors"][which][index] for entry in group) + floor
        return 10. * math.log10(error(control) / error(proposed))
    scores = {s: delta("natural", i) for i, s in enumerate(ROLES)}
    active = list(scores.values())
    scores["four_stems"] = None if None in active else math.fsum(active) / 4
    for name in KINDS[1:]:
        scores[name] = delta(name, ROLES.index(name.split("_")[0]))
    return scores


def stats(changes):
    values = np.asarray([x for x in changes if x is not None], dtype=np.float64)
    if not values.size:
        return dict(n=0, wins=0, mean=None, worst=None, best=None, ci95=None)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite paired change")
    draws = np.random.default_rng(SEED).choice(values, size=(RULE["paired_resamples"], len(values)), replace=True)
    return dict(n=len(values), wins=int((values > 0.).sum()), mean=float(values.mean()),
                worst=float(values.min()), best=float(values.max()),
                ci95=np.percentile(draws.mean(axis=1), [2.5, 97.5]).tolist())


def criteria(stats_by_pair):
    """Only the specified primary comparisons contribute to admission."""
    primary = stats_by_pair["mixed_vs_released"]
    complete = primary["four_stems"]
    balanced = stats_by_pair["mixed_vs_equal"]["four_stems"]
    def enough(data):
        return data["n"] >= RULE["min_artists"]
    def improved(data, gain):
        return enough(data) and data["mean"] >= gain and data["ci95"][0] > 0.
    return dict(released=improved(complete, RULE["gain_db"]),
                equal=improved(balanced, RULE["phase_gain_db"]),
                wins=enough(complete) and complete["wins"] >= RULE["wins_fraction"] * complete["n"],
                stems=all(enough(primary[k]) and primary[k]["mean"] >= RULE["stem_floor_db"] for k in ROLES),
                exposures=all(enough(primary[k]) and primary[k]["mean"] >= RULE["intervention_floor_db"]
                              and primary[k]["worst"] >= RULE["intervention_min_db"] for k in KINDS[1:]))


def summarize(clips, records):
    schedule = clip_schedule(clips)
    if len(records) != len(clips):
        raise ValueError("Missing training-panel record")
    for row in records:
        if set(row) != set(KINDS):
            raise ValueError("Missing physical input")
        for view in row.values():
            validate_measurement(view)
    domains = {}
    for name in ("studio", "commercial"):
        artists = [indices for domain, indices in schedule if domain == name]
        comparisons = {}
        for a, b in PAIRS:
            values = [artist_scores([records[j] for j in indices], a, b) for indices in artists]
            comparisons[a+"_vs_"+b] = {k: stats([v[k] for v in values]) for k in METRICS}
        checks = criteria(comparisons)
        domains[name] = dict(artists=len(artists), comparisons=comparisons, criteria=checks, passed=all(checks.values()))
    return domains
