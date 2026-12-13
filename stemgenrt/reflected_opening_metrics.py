"""Paired artist statistics for the offline opening experiment."""
import math

from . import leading_silence_metrics as old
from . import reflected_opening as warm

lead = warm.lead
ROLES, KINDS = old.ROLES, old.KINDS
METRICS = (*old.METRICS, *(r+"_spill" for r in ROLES[:-1]), *(r+"_joint" for r in ROLES))
GUARDS = tuple(k for k in METRICS if k not in (*ROLES, "four_stems"))
PAIRS = (("mirror", "restart"), ("mirror", "silence"), ("mirror", "loop"), ("mirror", "reverse"),
         ("mirror", "short_reverse"), ("recorded", "restart"), ("loop", "restart"),
         ("reverse", "restart"), ("short_reverse", "restart"))
SCHEMA = "reflected-opening-evaluation-v1"
PROTOCOL = "3f8f45984467afaeec1397b733cd73118959982917b5125e768f62de66a8e8a7"
PREVIOUS = "5ee58f8b7d7963e34a3df4ad3c9064a9a74491a8cc5450fab03c2e64632b8074"
RESULT = "10176f3e37b518aba02ad2feb05b3f55616710d383c7bcd08e9337022a76130d"
RULE = dict(
    schema=SCHEMA, primary="mirror", baseline="restart", existing="silence", benchmark="recorded",
    systems=list(warm.SYSTEMS), patterns=dict(warm.PATTERNS), sample_rate=lead.RATE, opening=warm.OPENING,
    context=lead.ORIGIN, lead=lead.PREFIX, tail=lead.TAIL, intervals={k:list(v) for k,v in lead.INTERVALS.items()},
    artists=70, per_artist=2, excerpts=140, positions=9, physical_inputs=1260, matched_predictions=5040,
    minimum_artists=20, pairs=list(map(list, PAIRS)),
    summary=("Per artist sum stereo energies of both excerpts before the logarithm. Positive dB means that the first "
             "method has lower error. Exclude power-ineligible solos and per-stem inactive natural targets. Retain "
             "all silent targets for absence tests on nonempty mixes."),
    minimum_stereo_power=1.e-5, minimum_target_fraction=1.e-5, score_floor_fraction=1.e-8, seed=lead.SEED, draws=20000,
    primary_interval="onset", metric="four_stems", onset_db=.50, win_fraction=.60,
    minimum_bass_solo_db=.50, minimum_bass_spill_db=.50, mean_floor_db=-.03, worst_floor_db=-.50,
    strict_silence=("Also apply the original retained-silence criteria without modification. Both screens and "
                    "all new and fresh-start parity checks must pass."),
    secondary_db=.10, native_clips=[0,64,92], native_kinds=["natural","other_solo","bass_solo","bass_absent"],
    native_systems=["recorded","silence","restart","mirror"], native_comparisons=48, native_values=52690944,
    matched_native=36, known_exceptions=10362, known_failure="000/natural/silence",
    absolute=2.e-5, relative=2.e-4, maximum_new_outside=0, optimizer_updates=0, analytic_fits=0,
    fit_device=None, score_device="cuda", source=PREVIOUS, source_result=RESULT)


def validate(row, kind, interval):
    """Reject bad measurements even when a missing instrument makes the score ineligible."""
    start, stop = lead.INTERVALS[interval]
    if (kind not in KINDS or set(row) != {"frames", "target_energy", "mix_energy", "errors"}
            or type(row["frames"]) is not int or row["frames"] != stop-start
            or not old._positive(row["mix_energy"]) or set(row["errors"]) != set(warm.SYSTEMS)):
        raise ValueError("Incomplete interval or unexpected playback history")
    for x in (row["target_energy"], *row["errors"].values()):
        if len(x) != 4 or not all(old._positive(y) for y in x):
            raise ValueError("Expected four finite energies")
    if kind != "natural":
        name, mode = kind.split("_")
        idx = ROLES.index(name)
        if mode == "solo":
            for j, v in enumerate(row["target_energy"]):
                if not math.isclose(v, row["mix_energy"] if j == idx else 0., rel_tol=1.e-12):
                    raise ValueError("Changed solo")
        elif row["target_energy"][idx] != 0.:
            raise ValueError("The omitted source must be zero")


def artist(rows, test, reference):
    """Use the same two excerpts for every history and combine spill in energy units."""
    if (len(rows) != 2 or any(set(row) != set(KINDS) for row in rows) or (test, reference) not in PAIRS):
        raise ValueError("Unscheduled comparison")

    def change(kind, indices):
        clips = [row[kind] for row in rows]
        if not old.eligible(clips, kind):
            return None
        mix = math.fsum(t["mix_energy"] for t in clips)
        if kind == "natural":
            target = math.fsum(t["target_energy"][indices[0]] for t in clips)
            if target < mix*RULE["minimum_target_fraction"]:
                return None
        floor = max(1.e-24, RULE["score_floor_fraction"]*mix)

        def power(name):
            return floor + math.fsum(t["errors"][name][j] for t in clips for j in indices)
        return 10.*math.log10(power(reference)/power(test))

    scores = {name: change("natural", (i,)) for i, name in enumerate(ROLES)}
    stems = list(scores.values())
    scores["four_stems"] = None if None in stems else math.fsum(stems)/4.
    for i, name in enumerate(ROLES):
        for kind in ("_solo", "_absent"):
            scores[name+kind] = change(name+kind, (i,))
        scores[name+"_spill"] = change(name+"_solo", tuple(j for j in range(4) if i != j))
        scores[name+"_joint"] = change(name+"_solo", range(4))
    for i, key in enumerate(old.OFF_TARGET):
        scores[key] = change("other_solo", (i,))
    return scores


def criteria(observed):
    """Report the benefit, protection tests and cost controls as distinct decisions."""
    if set(observed) != {a+"_vs_"+b for a, b in PAIRS}:
        raise ValueError("Missing matched alternatives")
    for study in observed.values():
        if set(study) != set(lead.INTERVALS) or any(set(v) != set(METRICS) for v in study.values()):
            raise ValueError("Missing intervals or measurements")
    ready = all(q["n"] >= RULE["minimum_artists"] for times in observed.values()
                for values in times.values() for q in values.values())
    fresh = observed["mirror_vs_restart"]
    onset = fresh["onset"]
    natural = onset["four_stems"]
    benefit = (ready and natural["mean"] >= RULE["onset_db"] and natural["ci95"][0] > 0.
               and natural["wins"] >= math.ceil(RULE["win_fraction"]*natural["n"]))
    bass = (ready and onset["bass_solo"]["mean"] >= RULE["minimum_bass_solo_db"]
            and onset["bass_spill"]["mean"] >= RULE["minimum_bass_spill_db"])
    means = ready and all(v["mean"] >= RULE["mean_floor_db"] for section in fresh.values() for v in section.values())
    worst = ready and all(section[k]["worst"] >= RULE["worst_floor_db"] for section in fresh.values() for k in GUARDS)
    guards = old.criteria(observed["mirror_vs_silence"])
    historical = all(guards.values())
    extra = ready and all(observed["mirror_vs_"+name]["onset"]["four_stems"]["mean"] >= RULE["secondary_db"]
                          for name in ("loop", "reverse", "short_reverse"))
    checks = dict(complete=ready, opening=benefit, bass=bass, mean_preservation=means,
                  worst_preservation=worst, retained_silence=historical)
    return dict(checks=checks, original_checks=guards, reflection_advantage=extra, passed=all(checks.values()))


def summarize(clips, scores):
    pairs = old.phase.clip_schedule(clips)
    if len(scores) != len(clips):
        raise ValueError("Missing training clips")
    for score in scores:
        if set(score) != set(KINDS):
            raise ValueError("Missing intervention")
        for kind, measured in score.items():
            if (measured["exact_residual"] is not True or measured["same_suffix"] is not True
                    or set(measured["intervals"]) != set(lead.INTERVALS)):
                raise ValueError("Invalid observation")
            for interval, row in measured["intervals"].items():
                validate(row, kind, interval)
    domains = {}
    for group in ("commercial", "studio"):
        saved = {}
        for test, reference in PAIRS:
            by_time = {}
            for when in lead.INTERVALS:
                values = []
                for name, (a,b) in pairs:
                    if name != group:
                        continue
                    data = [{k:v["intervals"][when] for k,v in scores[i].items()} for i in (a,b)]
                    values.append(artist(data, test, reference))
                detail = {}
                for metric in METRICS:
                    ci = ((test, reference) == ("mirror","restart") and when == "onset" and metric == "four_stems"
                          or (test, reference) == ("mirror","silence") and when == "later" and metric == "other_to_bass")
                    detail[metric] = old.stats([row[metric] for row in values], ci)
                by_time[when] = detail
            saved[test+"_vs_"+reference] = by_time
        domains[group] = dict(comparisons=saved, **criteria(saved))
    return domains
