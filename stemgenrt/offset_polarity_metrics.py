"""Paired scores for sign-restored offsets on the original phase pilot excerpts."""
import math

from . import mirrored_phase_metrics as prior
from .offset_polarity import ARMS, PRIMARY

ROLES, KINDS, METRICS = prior.ROLES, prior.KINDS, prior.METRICS
SCHEMA = "offset-polarity-comparison-v1"
REFERENCE = "67312575312bc54b6363ebb2e88bf4b926cc541331372e594ab409ff5878c79c"
FROZEN = "d1f917cc857f7b6f9b40269da4c90c26efbd23b936678e0c51482f7721636d7c"
PAIRS = ((PRIMARY, "released"), (PRIMARY, "equal"), ("opposite", "released"),
         ("six", "released"), (PRIMARY, "six"), ("paired", "original"),
         ("negative", "released"), (PRIMARY, "paired"), (PRIMARY, "opposite"), ("released", "original"))
RULE = dict(schema=SCHEMA, reference=REFERENCE, arms=list(ARMS), pairs=[list(q) for q in PAIRS],
            primary=PRIMARY, signs=[1, -1, -1], origins=[0, 43, 85], weights=[.5, .25, .25],
            frames=153600, start=120832, stop=152576, native_cases=[0, 64, 92],
            native_inputs=["natural", "bass_solo", "vocals_solo", "vocals_absent"],
            score_device="cuda", fit_device=None, optimizer_updates=0, analytic_fits=0,
            paired_resamples=20000, seed=20261212, min_artists=20, gain_db=.010,
            equal_gain_db=.005, wins_fraction=.60, stem_floor_db=-.010,
            intervention_floor_db=-.030, intervention_min_db=-.50,
            absolute=2.e-5, relative=2.e-4, allowed_exceptions=0,
            unique_renders=6, physical_inputs=1260, matched_predictions=3780, native_values=117964800)


def check_reference():
    shared = ("frames", "start", "stop", "native_cases", "paired_resamples", "seed", "min_artists",
              "gain_db", "wins_fraction", "stem_floor_db", "intervention_floor_db", "intervention_min_db",
              "absolute", "relative", "allowed_exceptions")
    if (any(prior.RULE[k] != RULE[k] for k in shared) or prior.SEED != RULE["seed"]
            or RULE["equal_gain_db"] != prior.RULE["phase_gain_db"]):
        raise ValueError("The earlier paired scoring protocol changed")


def valid_hash(x):
    return type(x) is str and len(x) == 64 and all(c in "0123456789abcdef" for c in x)


def validate_measurement(view):
    if (type(view["frames"]) is not int or view["frames"] != RULE["stop"] - RULE["start"]
            or view["exact_residual"] is not True
            or set(view["errors"]) != set(ARMS) or set(view["source_sha256"]) != set(ARMS)
            or not all(valid_hash(v) for v in view["source_sha256"].values())):
        raise ValueError("Incomplete signed playback")
    for row in (view["target_energy"], *view["errors"].values(), [view["mix_energy"]] * 4):
        if len(row) != 4 or not all(type(x) in (float, int) and math.isfinite(x) and x >= 0. for x in row):
            raise ValueError("Invalid stereo energy")


def criteria(comparisons):
    """Keep the earlier primary test and apply the same limits to the signed arm only."""
    main = comparisons["signed_vs_released"]
    complete = main["four_stems"]
    equal = comparisons["signed_vs_equal"]["four_stems"]

    def enough(info):
        return info["n"] >= RULE["min_artists"]

    def improvement(info, threshold):
        return enough(info) and info["mean"] >= threshold and info["ci95"][0] > 0.

    return dict(released=improvement(complete, RULE["gain_db"]),
                equal=improvement(equal, RULE["equal_gain_db"]),
                wins=enough(complete) and complete["wins"] >= RULE["wins_fraction"] * complete["n"],
                stems=all(enough(main[k]) and main[k]["mean"] >= RULE["stem_floor_db"] for k in ROLES),
                exposures=all(enough(main[k]) and main[k]["mean"] >= RULE["intervention_floor_db"]
                              and main[k]["worst"] >= RULE["intervention_min_db"] for k in KINDS[1:]))


def summarize(clips, records):
    check_reference()
    schedule = prior.clip_schedule(clips)
    if len(records) != len(clips) or any(set(v) != set(KINDS) for v in records):
        raise ValueError("Missing artist excerpt or physical input")
    for item in records:
        for view in item.values():
            validate_measurement(view)
    groups = {}
    for group in ("studio", "commercial"):
        artists = [[records[i] for i in pair] for panel, pair in schedule if panel == group]
        interests = {}
        for a, b in PAIRS:
            values = [prior.artist_scores(artist, a, b) for artist in artists]
            interests[f"{a}_vs_{b}"] = {k: prior.stats([v[k] for v in values]) for k in METRICS}
        checks = criteria(interests)
        groups[group] = dict(artists=len(artists), comparisons=interests, criteria=checks, passed=all(checks.values()))
    return groups
