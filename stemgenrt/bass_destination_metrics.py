"""Artist-paired measurement of a guarded quarter-amplitude Bass transfer."""
import math

import numpy as np

from . import bass_destination as rule
from . import bass_spectrum_metrics as prior
from .rhythm_measurements import KINDS, ROLES

previous = prior.previous
SCHEMA = "bass-transfer-destination-v1"
PROTOCOL = "66fc40921d299c99eae13134469e4e0d534b2cb6ecd10cdce62c0689e9f40115"
ORIGINAL = "6dd570247d42b43075bf255c0a88fcc8a98f2d67f72ecc48465742f04f970a5b"
RESULT = "7d1b8d5f7bae66a219e0f79ef602dc0abbc2451fce66c1f86b8abf04e0548f88"
PANELS, SEED = prior.PANELS, prior.SEED
SYSTEMS = ("unchanged", *rule.ARMS)
RULE = dict(schema=SCHEMA, parent_plan=ORIGINAL, parent_result=RESULT,
            primary="joint", controls=list(rule.ARMS[:-1]), trials=PANELS, cuts=2,
            grid=[previous.START, previous.END, previous.LENGTH], rate=44100,
            arms=list(rule.ARMS), fft=8192, hop=4096, threshold_hz=250, low_share_exclusive=.5,
            peak_taper=512, activity_mean_square=1.e-5, large_exclusive=rule.LARGE, quiet_inclusive=rule.QUIET,
            gain=.25, seed=SEED, bootstrap=previous.REPS, minimum_cleared=4, minimum_pooled=.50,
            min_artists=25, physical_floor=-1.e-9, high_floor=-.10, natural_floor=-.02,
            individual_floor=-.50, mute_floor=-.05, score_device="cuda", optimizer_updates=0,
            analytic_fits=0, fit_device=None, exact_controls=1872, applied_only_if_flagged=True,
            replay_flagged=True, independent_artist_confirmation=False, deployment_qualified=False)


def validate(kind, row, old):
    """The unchanged and quarter-amplitude results must reproduce the archived measurements."""
    prior.validate(kind, old)
    measurements = row["measurements"]
    if (any(row[k] != old[k] for k in ("kind", "input", "input_sha256", "target", "dry_low", "bass_low"))
            or row["exact_residual"] is not True or row["bypass"] is not True
            or any(row[k] != measurements[k] for k in ("input", "dry_low", "bass_low"))
            or set(row["error"]) != set(SYSTEMS) or set(row["flags"]) != set(rule.ARMS)):
        raise ValueError("Different source, affected extra output or missing measurement")
    flags = rule.decide(measurements)
    if (any(row["flags"][k] is not v for k,v in flags.items()) or flags["strong"] is not old["flags"]["strong"]
            or row["error"]["strong"] != old["error"]["strong"]
            or set(row["high"]) != (set(SYSTEMS) if kind == "natural" else set())):
        raise ValueError("Wrong destination, control or high-frequency record")
    for name in SYSTEMS:
        expected = "strong" if flags.get(name) else "unchanged"
        if (row["error"][name] != old["error"][expected]
                or row["high"].get(name) != old["high"].get(expected)):
            raise ValueError("Returned estimates do not match the selected control")
    for idx, field in enumerate(("drums","bass","vocals","other")):
        if row["target"][idx] == 0. and not math.isclose(measurements[field], row["error"]["unchanged"][idx],
                                                         rel_tol=1e-11, abs_tol=1e-30):
            raise ValueError("Silent source energy differs from the original error")
    if row["target"][3] == 0. or kind == "other_solo":
        suffix = "" if row["target"][3] == 0. else "_to_input"
        for name, field in (("unchanged","other"),("strong","residual")):
            if not math.isclose(row["error"][name][3], measurements[field+suffix], rel_tol=1.e-11, abs_tol=1.e-30):
                raise ValueError("Wrong measured distance to silence or dry input")


def totals(groups):
    counts = {key:dict(caught=0, below_line=0, bass_flags=0, mix_flags=0, edits=0,
                       solo_costs=0, disagreements=0, other_costs=0) for key in rule.ARMS}
    candidates = non_bass = large = 0
    for artists in groups.values():
        for cuts in artists:
            for cut in cuts:
                for kind, row in cut.items():
                    active = row["input"] >= rule.spectrum.MIN_ENERGY
                    solo = active and kind in ("other_solo", "vocals_solo", "drums_solo")
                    natural = active and kind == "natural" and row["target"][1] >= rule.spectrum.MIN_ENERGY
                    leak = (kind == "other_solo" and active and
                            row["error"]["unchanged"][1] > .1*row["input"])
                    flags = row["flags"]
                    candidates += int(flags["large"])
                    non_bass += int(solo)
                    large += int(leak)
                    for arm, values in counts.items():
                        chosen = flags[arm]
                        loss = row["error"][arm][3] > row["error"]["unchanged"][3]
                        values["edits"] += int(chosen)
                        values["caught"] += int(leak and chosen)
                        values["below_line"] += int(leak and row["error"][arm][1] <= .1*row["input"])
                        values["bass_flags"] += int(active and kind == "bass_solo" and chosen)
                        values["mix_flags"] += int(natural and chosen)
                        values["solo_costs"] += int(solo and loss)
                        values["other_costs"] += int(kind == "other_solo" and active and loss)
                        values["disagreements"] += int(chosen != flags["joint"])
    t = counts["strong"]
    if ((large, non_bass, t["below_line"], t["solo_costs"], t["caught"], t["bass_flags"], t["mix_flags"])
            != (14,549,4,31,4,0,0) or counts["large"]["solo_costs"] != 3 or candidates < 19):
        raise ArithmeticError("Earlier spectrum and solo controls did not repeat")
    return candidates, counts


def summarize(groups):
    if {g:len(v) for g,v in groups.items()} != PANELS:
        raise ValueError("Missing development artists")
    for artists in groups.values():
        for cuts in artists:
            if len(cuts) != 2 or any(set(cut) != set(KINDS) for cut in cuts):
                raise ValueError("Missing development input")
    candidates, methods = totals(groups)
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
            failures = prior.failure_list(measurements)
            result[arm] = dict(metrics=measurements, failures=failures, passes=not failures)
        output[g] = result
    passing = [key for key in rule.ARMS if all(output[g][key]["passes"] for g in PANELS)
               and methods[key]["below_line"] >= RULE["minimum_cleared"] and not methods[key]["bass_flags"]
               and not methods[key]["mix_flags"] and not methods[key]["solo_costs"]]
    qualifies = RULE["primary"] in passing
    return dict(by_domain=output, passing=passing, qualifies=qualifies, triggers=methods,
                joint_repeats=candidates, require_joint=qualifies and not {"same","both_distances"}.intersection(passing))
