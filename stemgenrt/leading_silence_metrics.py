"""Predeclared shutdown and recovery comparisons for a frozen separator."""
import math
import numpy as np

from . import leading_silence as lead
from . import mirrored_phase_metrics as phase

SCHEMA = "leading-silence-replay-v1"
ROLES, KINDS = phase.ROLES, phase.KINDS
OFF_TARGET = ("other_to_drums", "other_to_bass", "other_to_vocals")
METRICS = (*phase.METRICS, *OFF_TARGET, "other_spill")
COMPARISONS = tuple(s for s in lead.SYSTEMS if s != "silence")
PLAYBACK = ("recorded","silence","restart")
RULE = dict(primary="restart", baseline="silence", systems=list(lead.SYSTEMS),
            metric="other_to_bass", interval="later", excerpts=140, per_artist=2, positions=9,
            width=lead.WIDTH, origin=lead.ORIGIN, silence=lead.PREFIX, short=lead.SHORT, gap=lead.GAP,
            level=lead.GAIN, intervals={k:list(v) for k,v in lead.INTERVALS.items()}, seed=lead.SEED,
            recorded_block=32768, postprocess_block=131072, score_floor_fraction=1.e-8,
            minimum_stereo_power=1.e-5, minimum_artists=20, draws=20000,
            gain_db=.50, win_fraction=.60, stem_floor_db=-.010, mean_floor_db=-.005,
            guard_mean_db=-.030, guard_worst_db=-.50, early_floor_db=-.030,
            native_clips=[0,64,92], native_kinds=["natural","other_solo","bass_solo","bass_absent"],
            native_systems=list(PLAYBACK), absolute=2.e-5, relative=2.e-4, maximum_outside=0)


def _positive(x):
    return type(x) in (int,float) and math.isfinite(x) and x >= 0.


def validate(row):
    if set(row) != {"frames","mix_energy","target_energy","errors"}:
        raise ValueError("Incomplete interval")
    if type(row["frames"]) is not int or row["frames"] < 1 or not _positive(row["mix_energy"]):
        raise ValueError("Invalid measurement length or input energy")
    if set(row["errors"]) != set(lead.SYSTEMS):
        raise ValueError("Missing history")
    for powers in (row["target_energy"],*row["errors"].values()):
        if len(powers)!=4 or not all(_positive(v) for v in powers):
            raise ValueError("Expected four nonnegative finite energies")


def eligible(rows, name):
    total = math.fsum(t["mix_energy"] for t in rows)
    if total <= 1.e-8:
        return False
    if name.endswith("_solo") and total < 2 * sum(t["frames"] for t in rows) * RULE["minimum_stereo_power"]:
        return False
    return True


def artist(rows, arm):
    """Pool two excerpts within an artist before taking the logarithm."""
    if (arm not in COMPARISONS or len(rows) != 2
            or any(set(r)!=set(KINDS) for r in rows)):
        raise ValueError("Unmatched excerpt pair")
    def change(kind, roles):
        both = [r[kind] for r in rows]
        if not eligible(both,kind):
            return None
        total = math.fsum(r["mix_energy"] for r in both)
        if kind=="natural" and math.fsum(r["target_energy"][roles[0]] for r in both) < 1.e-5*total:
            return None
        def value(key):
            power = math.fsum(r["errors"][key][j] for r in both for j in roles)
            return power + max(1.e-24,RULE["score_floor_fraction"]*total)
        return 10.*math.log10(value("silence")/value(arm))
    values = {name:change("natural",(j,)) for j,name in enumerate(ROLES)}
    stems = list(values.values())
    values["four_stems"] = None if None in stems else math.fsum(stems)/4
    for kind in KINDS[1:]:
        values[kind] = change(kind,(ROLES.index(kind.split("_")[0]),))
    for j,metric in enumerate(OFF_TARGET):
        values[metric] = change("other_solo",(j,))
    values["other_spill"] = change("other_solo",(0,1,2))
    return values


def stats(values, bootstrap):
    x = np.asarray([v for v in values if v is not None],np.float64)
    n = len(x)
    if not n:
        return dict(n=0, wins=0, mean=None, worst=None, best=None, ci95=None)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite error change")
    result = dict(n=n, wins=int((x>0).sum()), mean=float(x.mean()), worst=float(x.min()), best=float(x.max()), ci95=None)
    if bootstrap:
        draws = np.random.default_rng(lead.SEED).choice(x, size=(RULE["draws"],n), replace=True)
        result["ci95"] = np.percentile(draws.mean(1), [2.5,97.5]).tolist()
    return result


def criteria(primary):
    checks = {}
    later = primary[RULE["interval"]]
    score = later[RULE["metric"]]
    checks["complete"] = all(section[k]["n"] >= RULE["minimum_artists"] for section in primary.values() for k in METRICS)
    if not checks["complete"]:
        return checks
    checks["leakage"] = (score["mean"] >= RULE["gain_db"] and score["ci95"][0] > 0.
                          and score["wins"] >= math.ceil(score["n"]*RULE["win_fraction"]))
    checks["all_leakage"] = (later["other_spill"]["mean"] >= 0. and later["other_solo"]["mean"] >= 0.
                             and all(later[k]["mean"] >= RULE["guard_mean_db"] for k in OFF_TARGET))
    checks["natural"] = (later["four_stems"]["mean"] >= RULE["mean_floor_db"]
                         and all(later[k]["mean"] >= RULE["stem_floor_db"] for k in ROLES))
    checks["true_bass"] = later["bass_solo"]["mean"] >= RULE["stem_floor_db"]
    checks["interventions"] = all(later[k]["mean"] >= RULE["guard_mean_db"] and later[k]["worst"] >= RULE["guard_worst_db"]
                                  for k in (*KINDS[1:],*OFF_TARGET,"other_spill"))
    checks["earlier"] = all(primary[interval][k]["mean"] >= RULE["early_floor_db"]
                            for interval in ("onset","middle") for k in METRICS)
    return checks


def summarize(clips, scores):
    pairs = phase.clip_schedule(clips)
    if len(scores)!=len(clips):
        raise ValueError("Expected all training excerpts")
    for score in scores:
        if set(score)!=set(KINDS):
            raise ValueError("Missing physical inputs")
        for kind,record in score.items():
            if set(record["intervals"])!=set(lead.INTERVALS) or not record["exact_residual"] or not record["same_suffix"]:
                raise ValueError("Incomplete common continuation")
            for interval,(start,stop) in lead.INTERVALS.items():
                row = record["intervals"][interval]
                validate(row)
                if row["frames"]!=stop-start:
                    raise ValueError("Incorrect scoring interval")
                if kind!="natural":
                    role,mode=kind.split("_")
                    j = ROLES.index(role)
                    if mode=="solo":
                        if any(not math.isclose(v, row["mix_energy"] if k==j else 0., rel_tol=1.e-12)
                               for k,v in enumerate(row["target_energy"])):
                            raise ValueError("Wrong isolated target")
                    elif row["target_energy"][j] != 0.:
                        raise ValueError("Missing target must be zero")
    domains = {}
    for group in ("commercial","studio"):
        saved = {}
        for arm in COMPARISONS:
            by_time = {}
            for interval in lead.INTERVALS:
                values = []
                for label,(a,b) in pairs:
                    if label!=group:
                        continue
                    data = [{k:entry["intervals"][interval] for k,entry in scores[j].items()} for j in (a,b)]
                    values.append(artist(data,arm))
                by_time[interval] = {k:stats([row[k] for row in values], arm==RULE["primary"]) for k in METRICS}
            saved[arm] = by_time
        checks = criteria(saved[RULE["primary"]])
        domains[group] = dict(comparisons=saved, checks=checks, passed=all(checks.values()))
    return domains
