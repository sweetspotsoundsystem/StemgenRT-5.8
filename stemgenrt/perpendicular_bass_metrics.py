"""Artist-paired safety and utility tests for the Bass and Other correction."""
import math

import numpy as np

from . import perpendicular_bass as model
from . import rhythm_measurements as audio

SYSTEMS = (*model.CONTROLS, *model.ARMS)
PANELS = {"studio":40, "commercial":64}
START, END, LENGTH = 88064, 220416, 220544
FRAMES = END - START
ACTIVE = 2 * FRAMES * 1.e-5
BLOCKS = LENGTH // model.BLOCK
TARGETS = (1, 3)
REPS = 20000
SEED = 2026121228
RULE = dict(primary="acoustic", controls=list(SYSTEMS), domains=PANELS, paired_resamples=REPS,
            seed=SEED, start=START, end=END, length=LENGTH, inputs=list(audio.KINDS),
            min_artists=25, active_mean_square=1.e-5, floor=1.e-12,
            other_solo_pooled=.50, other_solo_mean=.10, other_solo_wins=.60,
            bass_absent_pooled=.10, natural_mean=-.02, natural_worst=-.50,
            high_band_min=-.10, high_band_from_hz=2500, other_missing_mean=-.05,
            remaining_mean=-.05, maximum_physical_loss=1.e-9,
            comparison_leak=.10, comparison_natural=.05, comparison_cost=.02)


def _valid(x):
    return type(x) in (float, int) and math.isfinite(x) and x >= 0.


def validate(kind, row):
    if (kind not in audio.KINDS or row["kind"] != kind or row["exact_residual"] is not True
            or row["bypass"] is not True or row["protected"] is not True
            or len(row["input_sha256"]) != 64 or len(bytes.fromhex(row["input_sha256"])) != 32
            or len(row["target"]) != 4 or not all(_valid(v) for v in row["target"])
            or not _valid(row["input"]) or set(row["error"]) != set(SYSTEMS)
            or set(row["blocks"]) != set(SYSTEMS[1:])):
        raise ValueError("Invalid corrected signal or input")
    if kind.endswith("_solo") and row["target"] != [
        row["input"] if kind == s + "_solo" else 0. for s in audio.ROLES
    ]:
        raise ValueError("Solo target mismatch")
    if kind.endswith("_absent") and row["target"][audio.ROLES.index(kind[:-7])] != 0.:
        raise ValueError("Nonzero muted target")
    for key in SYSTEMS:
        values = row["error"][key]
        if len(values) != 4 or not all(_valid(v) for v in values):
            raise ValueError("Invalid error energy")
        base = row["error"][SYSTEMS[0]]
        if values[0] != base[0] or values[2] != base[2]:
            raise ValueError("Drums or Vocal sample changed")
        if key == SYSTEMS[0]:
            continue
        entry = row["blocks"][key]
        if (any(type(entry[k]) is not int for k in ("failed", "changed"))
                or entry["failed"] < 0 or entry["changed"] < 0
                or entry["failed"] + entry["changed"] > BLOCKS
                or not _valid(entry["mean"]) or not 0. <= entry["mean"] <= 1.
                or (key in ("quarter","full") and entry["mean"] != {"quarter":.25,"full":1.}[key])):
            raise ValueError("Invalid transfer counts")
        for i in TARGETS:
            if kind.endswith("_solo") or kind == audio.ROLES[i] + "_absent":
                if values[i] > base[i] + 1.e-12 * max(1.e-12, base[i]):
                    raise ValueError("A protected physical distance increased")
    band = row["high"]
    if kind == "natural":
        if set(band) != set(SYSTEMS) or not all(_valid(band[k]) for k in SYSTEMS):
            raise ValueError("Missing spectral measurement")
    elif band:
        raise ValueError("Unexpected spectral measurement")


def paired(cuts, kind, target, system, base="unchanged", *, high=False):
    selected = []
    for cut in cuts:
        r = cut[kind]
        active = r["input"] if kind.endswith("_solo") or kind == audio.ROLES[target] + "_absent" else r["target"][target]
        if active >= ACTIVE:
            selected.append(r)
    if not selected:
        return None
    values = []
    for tag in (base, system):
        values.append(sum(r["high"][tag] if high else r["error"][tag][target] for r in selected))
    return tuple(values)


def _db(a, b):
    return 10. * math.log10((a + 1.e-12) / (b + 1.e-12))


def stats(rows, indices):
    pairs = [r for r in rows if r is not None]
    if not pairs:
        return dict(n=0, mean=None, pooled=None, lower=None, upper=None, worst=None, wins=0)
    vals = np.asarray([_db(a,b) for a,b in pairs])
    low, high = np.quantile(vals[indices[len(vals)]].mean(1), (.025, .975))
    return dict(n=len(vals), mean=float(vals.mean()), pooled=_db(*map(sum, zip(*pairs))),
                lower=float(low), upper=float(high), worst=float(vals.min()), wins=int((vals > 0.).sum()))


def limits(scores):
    failures = []
    def require(test, label):
        if not test:
            failures.append(label)
    for key, v in scores.items():
        if v["n"] < RULE["min_artists"]:
            failures.append(key + "/coverage")
            continue
        kind, stem = key.split("/")
        if key == "other_solo/bass":
            require(v["pooled"] >= RULE["other_solo_pooled"], key + "/pooled")
            require(v["mean"] >= RULE["other_solo_mean"] and v["lower"] > 0., key + "/mean")
            require(v["wins"] >= v["n"] * RULE["other_solo_wins"], key + "/wins")
        if key == "bass_absent/bass":
            require(v["pooled"] >= RULE["bass_absent_pooled"] and v["lower"] > 0., key + "/pooled")
        if kind.endswith("_solo") or kind == stem + "_absent":
            require(v["worst"] >= -RULE["maximum_physical_loss"], key + "/protection")
        elif key == "natural/high":
            require(v["pooled"] >= RULE["high_band_min"], key + "/pooled")
        elif kind == "natural":
            require(v["mean"] >= RULE["natural_mean"] and v["worst"] >= RULE["natural_worst"], key + "/quality")
        else:
            floor = RULE["other_missing_mean"] if kind == "other_absent" else RULE["remaining_mean"]
            require(v["mean"] >= floor, key + "/quality")
    return failures


def better_than(simple, learned):
    """Additional comparison, kept separate from the primary acoustic screen."""
    keys = ("other_solo/bass", "natural/bass", "natural/other")
    if any(min(simple[k]["n"], learned[k]["n"]) < RULE["min_artists"] for k in keys):
        return False
    leak = learned[keys[0]]["pooled"] - simple[keys[0]]["pooled"]
    changes = [learned[k]["mean"] - simple[k]["mean"] for k in keys[1:]]
    return ((leak >= RULE["comparison_leak"] and min(changes) >= -RULE["comparison_cost"])
            or (leak >= -RULE["comparison_leak"] and min(changes) >= -RULE["comparison_cost"]
                and sum(changes) / 2 >= RULE["comparison_natural"]))


def summarize(groups):
    if {k:len(v) for k, v in groups.items()} != PANELS:
        raise ValueError("Incomplete artist panel")
    outcome = {}
    for g, n in PANELS.items():
        slots = {}
        for cuts in groups[g]:
            if len(cuts) != 2 or any(set(r) != set(audio.KINDS) for r in cuts):
                raise ValueError("Missing artist views")
            for cut in cuts:
                for k, r in cut.items():
                    validate(k, r)
        result = {}
        for name in SYSTEMS[1:]:
            measures = {}
            for k in audio.KINDS:
                for t, high in ((1,False),(3,False),(1,True)):
                    if high and k != "natural":
                        continue
                    pairs = [paired(c, k, t, name, high=high) for c in groups[g]]
                    size = sum(a is not None for a in pairs)
                    if size and size not in slots:
                        rng = np.random.default_rng(SEED + n*100 + size)
                        slots[size] = rng.integers(size, size=(REPS, size), dtype=np.int32)
                    key = k + "/" + ("high" if high else audio.ROLES[t])
                    measures[key] = stats(pairs, slots)
            failures = limits(measures)
            result[name] = dict(metrics=measures, failures=failures, passes=not failures)
        outcome[g] = result
    passing = [name for name in SYSTEMS[1:] if all(outcome[g][name]["passes"] for g in PANELS)]
    added = {s:all(better_than(outcome[g][s]["metrics"], outcome[g]["acoustic"]["metrics"])
                  for g in PANELS) for s in ("quarter","full","level")}
    return dict(by_domain=outcome, passing=passing, qualifies=RULE["primary"] in passing,
                added_value=added, advance_learned=RULE["primary"] in passing and all(added.values()))
