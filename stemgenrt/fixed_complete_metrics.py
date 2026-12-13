"""Registered song-level comparisons and matched local loss counts."""
from collections import defaultdict
import math

import numpy as np

from . import fixed_complete as audio

PROTOCOL = "2d7bffd4a4988dc83cb3e3267c5d21db98bc22a1fe70e6b16ea393f8fbe47dbc"
CATALOGUE = "f86b2d69f91d0d2744353ad458850936d6617032da4365ff7ed84c6e3a3c4fd0"
SOURCE = "d18dbed4e6696e2af73b6e55c29cae014657416abf2ed4ee09743ccb0e8e99f4"
REFERENCE = "84e94b2aa48a0fea8024e718b2ec3284f144ccdef6ee76778259f592c709a587"
PILOT = "7b60c8c0928011ddb24d6fd8e09cf29e2940d942c5a883ae31b42bc656fbdea3"
RULE = {
    "schema": "fixed-drums-natural-recordings-v1",
    "method": "fixed",
    "bases": [
        "released",
        "inward"
    ],
    "recorded_controls": [
        "original",
        "released",
        "raw",
        "legacy",
        "inward"
    ],
    "groups": {
        "studio": 40,
        "commercial": 64,
        "external": 53
    },
    "group_frames": {
        "studio": 463726748,
        "commercial": 1033028646,
        "external": 566106930
    },
    "equal_collections": [
        "studio",
        "external"
    ],
    "total_frames": 2062862324,
    "excluded_kinds": [
        "solo",
        "absent"
    ],
    "physical_inputs": 157,
    "repeat_first_by_group": True,
    "repeats": 3,
    "seed": 20261589,
    "bootstrap_seed": 20261636,
    "resamples": 20000,
    "minimum_gain": 0.01,
    "mean_relative_floor": -0.001,
    "lower_relative_floor": -0.003,
    "stem_relative_floor": -0.003,
    "max_stem_loss": 0.05,
    "min_changed": 0.05,
    "reduce_losses_by": 0.5,
    "original_losses": 49,
    "minimum_average_wins": 0.95,
    "energy_ratio": 0.00001,
    "floor": 1e-8,
    "segment": 32768,
    "partial_segment": "global_only",
    "local_min_power": 0.000001,
    "material_loss": 0.25,
    "max_fraction_increase": 0.001,
    "drift_control": "all five historical hashes, squared errors, powers and both protection counts",
    "schedule": "four",
    "block": 1024,
    "sample_rate": 44100,
    "score_device": "cuda",
    "optimizer_updates": 0,
    "analytic_fits": 0,
    "fit_device": None,
    "independent_holdout": False,
    "deployment_qualified": False
}
ROLES = audio.STEMS
STATS = (*ROLES, "four_stems")
PAIRS = (("inward", "released"), ("fixed", "released"), ("fixed", "inward"))


def segment_losses(matrix, frames):
    """Pool matching windows without silently treating the final tail as a full window."""
    count = frames // RULE["segment"]
    if matrix.shape != ((frames + audio.STEP - 1) // audio.STEP, audio.WIDTH):
        raise ValueError("Incorrect segment count")
    complete = matrix[:count]
    if not np.isfinite(complete).all() or (complete < 0.).any():
        raise ValueError("Invalid segment power")
    dry = complete[:, :1]
    target = complete[:, 1:5]
    active = (target >= RULE["local_min_power"] * (2 * audio.STEP)) & (target >= RULE["energy_ratio"] * dry)
    floor = np.maximum(1.e-24, RULE["floor"] * dry)
    limit = (complete[:, 5:9] + floor) * (10. ** (RULE["material_loss"] / 10.))
    earlier = (complete[:, 9:13] + floor > limit) & active
    fixed = (complete[:, 13:17] + floor > limit) & active
    if fixed[:, 0].any() or not np.array_equal(complete[:, 5], complete[:, 13]):
        raise ValueError("Local Drums measurements changed")
    return {stem: dict(active=int(active[:, j].sum()), earlier=int(earlier[:, j].sum()),
                       fixed=int(fixed[:, j].sum()), both=int((earlier[:, j] & fixed[:, j]).sum()))
            for j, stem in enumerate(ROLES)}


def observation(record, previous):
    m = audio.verify(record, previous)
    dry = previous["mix_energy"]
    if dry <= 1.e-8 or any(v < dry * RULE["energy_ratio"] for v in previous["target_energy"]):
        raise ValueError("All sources must be active for the complete recording")
    floor = max(1.e-24, dry * RULE["floor"])
    losses = dict(previous["errors"], fixed=record["fixed_errors"])
    comparisons = {}
    for a, b in PAIRS:
        diff = [10. * math.log10((v + floor) / (u + floor))
                for u, v in zip(losses[a], losses[b], strict=True)]
        comparisons[a + "_vs_" + b] = dict(zip(STATS, [*diff, math.fsum(diff) / 4], strict=True))
    bound = record["bounds"]
    return dict(metrics=comparisons, blocks=bound["blocks"], changed=bound["changed_blocks"],
                frames=previous["frames"], local=segment_losses(m, previous["frames"]))


def statistics(group, rows):
    """One paired score per artist. Use the same stratified resamples for every contrast."""
    by_root = defaultdict(list)
    for root, obs in rows:
        by_root[root].append(obs)
    if not by_root or any(not k for k in by_root):
        raise ValueError("Missing collection")
    rng = np.random.default_rng(RULE["bootstrap_seed"])
    samples = [by_root[k] for k in sorted(by_root)]
    sizes = [len(v) for v in samples]
    draws = [rng.integers(n, size=(RULE["resamples"], n)) for n in sizes]
    weights = np.ones(len(sizes)) if group in RULE["equal_collections"] else sizes
    measures = {}
    for a, b in PAIRS:
        key = a + "_vs_" + b
        result = {}
        for stem in STATS:
            values = [np.asarray([obs["metrics"][key][stem] for obs in group_rows], dtype=np.float64)
                      for group_rows in samples]
            if not all(np.isfinite(v).all() for v in values):
                raise ValueError("Non-finite song score")
            scores = np.concatenate(values)
            draw = [v[idx].mean(1) for v, idx in zip(values, draws, strict=True)]
            lo, hi = np.quantile(np.average(draw, axis=0, weights=weights), [.025, .975])
            result[stem] = dict(mean=float(np.average([v.mean() for v in values], weights=weights)),
                                lower=float(lo), upper=float(hi), worst=float(scores.min()),
                                wins=int((scores > 0.).sum()), losses=int((scores < 0.).sum()))
        measures[key] = result
    return measures


def check_group(d):
    n = d["count"]
    current = d["stats"]["fixed_vs_released"]
    change = d["stats"]["fixed_vs_inward"]
    mean, shift = current["four_stems"], change["four_stems"]
    local = d["local"]
    return dict(
        gain=mean["mean"] >= RULE["minimum_gain"] and mean["lower"] > 0.,
        wins=mean["wins"] >= RULE["minimum_average_wins"] * n,
        retained=shift["mean"] >= RULE["mean_relative_floor"] and shift["lower"] >= RULE["lower_relative_floor"],
        equal_drums=current["drums"]["wins"] == current["drums"]["losses"] == 0,
        nonnegative=all(current[s]["mean"] >= 0. for s in ROLES[1:]),
        individual=all(change[s]["mean"] >= RULE["stem_relative_floor"] and
                       change[s]["worst"] >= -RULE["max_stem_loss"] for s in ROLES[1:]),
        coverage=d["blocks"] > 0 and d["changed"] > RULE["min_changed"] * d["blocks"],
        local=all(local[s]["active"] > 0 and
                  local[s]["fixed"] - local[s]["earlier"] <= RULE["max_fraction_increase"] * local[s]["active"]
                  for s in ROLES[1:]))


def panel(group, rows):
    if len(rows) != RULE["groups"][group]:
        raise ValueError("Incomplete artist group")
    total = sum(v["frames"] for _, v in rows)
    if total != RULE["group_frames"][group]:
        raise ValueError("Incomplete recordings")
    def lost(row, name):
        return any(row["metrics"][name + "_vs_released"][s] < 0 for s in ROLES)
    before = [lost(row, "inward") for _, row in rows]
    after = [lost(row, "fixed") for _, row in rows]
    local = {s: {k: sum(v["local"][s][k] for _, v in rows)
                 for k in ("active", "earlier", "fixed", "both")} for s in ROLES}
    for c in local.values():
        if (not 0 <= c["both"] <= min(c["earlier"], c["fixed"])
                or c["earlier"] + c["fixed"] - c["both"] > c["active"]):
            raise ValueError("Impossible paired window counts")
    d = dict(count=len(rows), frames=total, stats=statistics(group, rows), local=local,
             before=sum(before), after=sum(after), both=sum(a and b for a, b in zip(before, after, strict=True)),
             blocks=sum(v["blocks"] for _, v in rows), changed=sum(v["changed"] for _, v in rows))
    d["criteria"] = check_group(d)
    return d


def summarize(groups):
    if set(groups) != set(RULE["groups"]):
        raise ValueError("Missing catalogue")
    results = {group: panel(group, groups[group]) for group in RULE["groups"]}
    previous = sum(x["before"] for x in results.values())
    fixed = sum(x["after"] for x in results.values())
    if previous != RULE["original_losses"] or sum(x["frames"] for x in results.values()) != RULE["total_frames"]:
        raise ArithmeticError("Complete-song baseline changed")
    fewer = fixed <= previous * (1. - RULE["reduce_losses_by"])
    return dict(panels=results, before=previous, after=fixed, fewer=fewer,
                qualifies=fewer and all(all(x["criteria"].values()) for x in results.values()))
