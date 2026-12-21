"""Predeclared passage checks and artist-level error comparisons for joint spectral evidence."""
import math

import numpy as np

from . import bass_spectrum_agreement as rule
from . import perpendicular_bass_metrics as previous
from .rhythm_measurements import KINDS, ROLES

SCHEMA = "bass-spectrum-agreement-v1"
SEED = 2026121301
SYSTEMS = ("unchanged", *rule.ARMS)
PANELS = previous.PANELS
RULE = dict(primary="both", methods=list(SYSTEMS), trials=PANELS, kinds=list(KINDS), start=previous.START,
            end=previous.END, length=previous.LENGTH, samples=rule.LENGTH, n_fft=rule.WIDTH, hop=rule.HOP,
            high_start_bin=rule.FIRST_HIGH, frequency=rule.CUTOFF, max_low_fraction_exclusive=.5,
            active_mean_square=1.e-5, half=.5, strong=.25, fade=rule.EDGE, bootstrap_seed=SEED,
            resamples=previous.REPS, high_band=2500, floor=1.e-12, min_artists=25,
            isolated_threshold=.1, min_caught=4, min_pooled=.50, physical_floor=-1.e-9,
            natural_mean=-.02, natural_worst=-.5, mute_mean=-.05, high_floor=-.10)
EXPECTED = dict(other_active=201, high_leaks=14, dry_caught=7, true_bass=180, dry_bass=0,
                natural_active=180, dry_mix=48, known_cost=7, proved_exclusions=14)


def positive(a):
    return type(a) in (float, int) and math.isfinite(a) and a >= 0.


def validate(kind, row):
    if (kind not in KINDS or row["kind"] != kind or row["bypass"] is not True
            or row["exact_residual"] is not True or not positive(row["input"])
            or len(row["input_sha256"]) != 64 or len(bytes.fromhex(row["input_sha256"])) != 32
            or len(row["target"]) != 4 or not all(positive(v) for v in row["target"])
            or set(row["error"]) != set(SYSTEMS) or set(row["flags"]) != set(rule.ARMS)
            or not all(positive(row[k]) and row[k] <= 1. for k in ("dry_low","bass_low"))):
        raise ValueError("Invalid agreement record")
    if kind.endswith("_solo") and row["target"] != [
        row["input"] if s + "_solo" == kind else 0. for s in ROLES
    ]:
        raise ValueError("Incorrect isolated reference")
    if kind.endswith("_absent") and row["target"][ROLES.index(kind[:-7])] != 0.:
        raise ValueError("Incorrect missing source")
    active = row["input"] >= rule.MIN_ENERGY
    dry, estimate = active and row["dry_low"] < .5, active and row["bass_low"] < .5
    flags = dict(dry=dry, estimate=estimate, both=dry and estimate, strong=dry and estimate, flat_dry=dry)
    if any(row["flags"][k] is not v for k,v in flags.items()):
        raise ValueError("Inconsistent spectral condition")
    if kind == "natural":
        if set(row["high"]) != set(SYSTEMS) or not all(positive(v) for v in row["high"].values()):
            raise ValueError("Invalid high frequency check")
    elif row["high"]:
        raise ValueError("Unexpected spectral check")
    base = row["error"]["unchanged"]
    for k in SYSTEMS:
        v = row["error"][k]
        if (len(v) != 4 or not all(positive(p) for p in v) or v[0] != base[0] or v[2] != base[2]):
            raise ValueError("Bypass, shape or energy changed")
        if k == "unchanged":
            continue
        if not flags[k] and (v != base or (kind == "natural" and row["high"][k] != row["high"]["unchanged"])):
            raise ValueError("Unselected signal was modified")
        if row["target"][1] == 0.:
            if v[1] > base[1] + 1.e-12*max(1.e-12, base[1]):
                raise ValueError("Attenuation increased silent-target Bass")
            if k == "flat_dry" and flags[k] and not math.isclose(v[1], .25*base[1], rel_tol=1.e-11, abs_tol=1.e-30):
                raise ValueError("Flat-gain check failed")
    if flags["both"]:
        if row["error"]["both"] != row["error"]["dry"] or row["error"]["both"] != row["error"]["estimate"]:
            raise ValueError("Equal half-strength transfers must agree exactly")


def condition_totals(groups):
    counts = dict.fromkeys(EXPECTED, 0)
    methods = {k:dict(caught=0, below_line=0, bass_flags=0, mix_flags=0, mix_costs=0, known_costs=0)
               for k in rule.ARMS}
    for artists in groups.values():
        for cuts in artists:
            for cut in cuts:
                b, x, o = (cut[k] for k in ("bass_solo", "natural", "other_solo"))
                active = b["input"] >= rule.MIN_ENERGY
                natural = active and x["input"] >= rule.MIN_ENERGY
                other = o["input"] >= rule.MIN_ENERGY
                leak = other and o["error"]["unchanged"][1] > .1 * o["input"]
                bad = natural and x["flags"]["dry"]
                costs = bad and 9*x["error"]["unchanged"][1] < x["target"][1]
                if b["input"] != x["target"][1]:
                    raise ValueError("Solo and mixture Bass target differ")
                # With this exact frame grid the Hann analysis power is between
                # 0.5 and 1 times the waveform power, after FFT normalization.
                f = b["dry_low"]
                bound = .25 * max(0., math.sqrt(f)-math.sqrt(1.-f))**2
                excluded = natural and x["error"]["unchanged"][1]/b["input"] + 1.e-10 < bound
                if excluded and x["flags"]["estimate"]:
                    raise ValueError("The measured estimate contradicts the error bound")
                if costs and x["error"]["flat_dry"][1] <= x["error"]["unchanged"][1]:
                    raise ValueError("The half-amplitude control contradicted the norm bound")
                for k, v in dict(other_active=other, high_leaks=leak, dry_caught=leak and o["flags"]["dry"],
                                 true_bass=active, dry_bass=active and b["flags"]["dry"], natural_active=natural,
                                 dry_mix=bad, known_cost=costs, proved_exclusions=bad and excluded).items():
                    counts[k] += int(v)
                for name, record in methods.items():
                    record["caught"] += int(leak and o["flags"][name])
                    record["below_line"] += int(leak and o["error"][name][1] <= .1*o["input"])
                    record["bass_flags"] += int(active and b["flags"][name])
                    record["mix_flags"] += int(natural and x["flags"][name])
                    record["mix_costs"] += int(natural and x["error"][name][1] > x["error"]["unchanged"][1])
                    record["known_costs"] += int(costs and x["flags"][name])
    return counts, methods


def failure_list(measures):
    failures = []
    for name, r in measures.items():
        condition, target = name.split("/")
        if r["n"] < RULE["min_artists"]:
            failures.append(name + "/coverage")
            continue
        if name == "other_solo/bass" and (r["pooled"] < RULE["min_pooled"] or r["wins"] < 1):
            failures.append(name + "/spill")
        if condition.endswith("_solo") or condition == target + "_absent":
            if r["worst"] < RULE["physical_floor"]:
                failures.append(name + "/physical")
        elif target == "high":
            if r["pooled"] < RULE["high_floor"]:
                failures.append(name + "/high")
        elif condition == "natural":
            if r["mean"] < RULE["natural_mean"] or r["worst"] < RULE["natural_worst"]:
                failures.append(name + "/natural")
        elif r["mean"] < RULE["mute_mean"]:
            failures.append(name + "/muted")
    return failures


def summarize(groups):
    if {g:len(v) for g,v in groups.items()} != PANELS:
        raise ValueError("Missing development artists")
    for artists in groups.values():
        for cuts in artists:
            if len(cuts) != 2 or any(set(cut) != set(KINDS) for cut in cuts):
                raise ValueError("Missing development input")
            for cut in cuts:
                for k,v in cut.items():
                    validate(k, v)
    totals, methods = condition_totals(groups)
    if totals != EXPECTED:
        raise ValueError("Changed earlier active passages or frequency warnings")
    output = {}
    for g,n in PANELS.items():
        draws = {}
        result = {}
        for arm in rule.ARMS:
            measurements = {}
            for k in KINDS:
                for t, high in ((1,False),(3,False),(1,True)):
                    if high and k != "natural":
                        continue
                    pairs = [previous.paired(c, k, t, arm, high=high) for c in groups[g]]
                    size = sum(a is not None for a in pairs)
                    if size and size not in draws:
                        rng = np.random.default_rng(SEED + n*100 + size)
                        draws[size] = rng.integers(size, size=(previous.REPS, size), dtype=np.int32)
                    key = k + "/" + ("high" if high else ROLES[t])
                    measurements[key] = previous.stats(pairs, draws)
            failures = failure_list(measurements)
            result[arm] = dict(metrics=measurements, failures=failures, passes=not failures)
        output[g] = result
    passing = [k for k in rule.ARMS if all(output[g][k]["passes"] for g in PANELS)
               and methods[k]["caught"] >= RULE["min_caught"] and not methods[k]["bass_flags"]
               and not methods[k]["known_costs"]]
    return dict(by_domain=output, passing=passing, qualifies=RULE["primary"] in passing,
                confirmed_counts=totals, triggers=methods)
