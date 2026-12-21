"""Predeclared paired comparisons for the three CUDA-trained fourth-pass blends."""
from collections import defaultdict
import numpy as np

from . import disagreement_fusion as model
from . import fixed_drums_metrics as control

PROTOCOL = "96fa2ba546672619b08d294b70ae1c4c9db5443ac0a60c536ef7efb535a8a893"
PILOT = "7b60c8c0928011ddb24d6fd8e09cf29e2940d942c5a883ae31b42bc656fbdea3"
ORIGINAL = "7e335433ec89fff34dddb3bec571a25a22fbf1f39da83e097926bee78b7469e5"
ENDPOINT = "eb53232c422294b62397b72f3e3eb403bd0a485cfb7b754ca303b18138d8ce4e"
MOMENTS = "3f58dd76730ddbea294ebc6c9c89d184f72ec625be67dff85567a6e7a66c9ef3"
RULE = {
    "schema": "disagreement-fourth-pass-v1",
    "training": "cuda",
    "scoring": "cuda",
    "seed": 20261637,
    "bootstrap_seed": 20261637,
    "resamples": 20000,
    "methods": {
        "constant": 6,
        "reverse_size": 12,
        "disagreement": 12
    },
    "primary": "disagreement",
    "training_artists": 64,
    "development": {
        "studio": 40,
        "commercial": 64
    },
    "crop": 296960,
    "start": 120832,
    "stop": 176128,
    "block": 1024,
    "bands": [
        250,
        2500
    ],
    "taps": 513,
    "origins": [
        0,
        43,
        85
    ],
    "base_weights": [
        0.5,
        0.25,
        0.25
    ],
    "primary_stems": [
        "bass",
        "vocals"
    ],
    "training_cuts": 1,
    "held_cuts": 2,
    "training_kinds": 7,
    "held_kinds": 9,
    "natural_weight": 0.7,
    "other_weight": 0.05,
    "training_count": 448,
    "held_count": 1872,
    "repeat_count": 18,
    "reference_scale": 4,
    "reverse_scale": 0.01,
    "level_floor": 1e-12,
    "relative_floor": 1e-8,
    "interpolation": "linear_between_block_centres_hold_edges",
    "bounds": [
        0,
        0.5
    ],
    "ridge_relative": 0.0005,
    "endpoint_penalty": 0.5,
    "max_kkt": 2e-10,
    "relative_error_floor": 0.001,
    "fit_device": "cuda",
    "score_device": "cuda",
    "optimizer_updates": 0,
    "analytic_fits": 3,
    "repeat_all_fits": True,
    "checkpoint_every_artists": 1,
    "extra_network_calls": 0,
    "baseline_gain": 0.01,
    "minimum_increment": 0.003,
    "minimum_floor": -0.003,
    "individual_floor": -0.05,
    "minimum_artists": 20,
    "min_changed": 0.05,
    "skip_drums": True,
    "require_control_superiority": True,
    "independent_confirmation": False,
    "deployment_qualified": False
}
METHODS = tuple(model.METHODS)
ROLES = control.ROLES
KINDS = control.KINDS
MEASURES = control.KEYS
PAIRS = (("fixed", "released"), ("constant", "released"), ("reverse_size", "released"),
         ("disagreement", "released"), ("constant", "fixed"), ("reverse_size", "fixed"),
         ("disagreement", "fixed"), ("disagreement", "constant"), ("disagreement", "reverse_size"))
ARMS = ("released", "fixed", *METHODS)


def validate_view(kind, row):
    if (kind not in KINDS or row["frames"] != 55296 or row["exact_residual"] is not True
            or set(row["proofs"]) != {"fixed", *METHODS}
            or not control._energy(row["mix_energy"]) or not control._digest(row["raw_sha256"])
            or any(set(row[key]) != set(ARMS) for key in ("errors", "hashes", "drum_hashes"))
            or any(not control._digest(h) for key in ("hashes", "drum_hashes") for h in row[key].values())
            or len(set(row["drum_hashes"].values())) != 1):
        raise ValueError("Invalid fourth-pass observation or changed Drums")
    for values in (row["target_energy"], *row["errors"].values()):
        if len(values) != 4 or not all(control._energy(v) for v in values):
            raise ValueError("Invalid error or target energy")
    base = row["errors"]["released"]
    for method, proof in row["proofs"].items():
        if (set(proof) != {"blocks", "changed_blocks", "source_inequalities", "violations"}
                or any(type(value) is not int for value in proof.values())
                or proof["violations"] or proof["blocks"] != 54 or proof["source_inequalities"] != 432
                or not 0 <= proof["changed_blocks"] <= 54):
            raise ValueError("Incomplete protection")
        current = row["errors"][method]
        if current[0] != base[0]:
            raise ValueError("Drums moved")
        if kind != "natural":
            j = ROLES.index(kind.split("_")[0])
            if current[j] > base[j] + 1.e-11 * max(1., base[j]):
                raise ArithmeticError("A protected physical input got worse")


def summarize_cells(cells, equal, cache):
    counts = {k: len(values) for k, values in sorted(cells.items())}
    if not counts or min(counts.values()) == 0:
        raise ValueError("Missing active artists in one or more collections")
    sizes = tuple(counts.values())
    if sizes not in cache:
        gen = np.random.default_rng(RULE["bootstrap_seed"])
        cache[sizes] = [gen.integers(n, size=(RULE["resamples"], n)) for n in sizes]
    values = [np.asarray(cells[g], dtype=np.float64) for g in counts]
    if not all(np.isfinite(x).all() for x in values):
        raise ArithmeticError("Invalid artist score")
    weights = np.ones(len(sizes)) if equal else np.asarray(sizes)
    draws = [v[idx].mean(1) for v, idx in zip(values, cache[sizes], strict=True)]
    lo, hi = np.quantile(np.average(draws, axis=0, weights=weights), [.025, .975])
    flat = np.concatenate(values)
    return dict(mean=float(np.average([v.mean() for v in values], weights=weights)),
                lower=float(lo), upper=float(hi), worst=float(flat.min()), wins=int((flat > 0).sum()),
                n=int(flat.size), counts=counts)


def decision(metrics, changed, blocks):
    base = metrics["disagreement_vs_released"]
    gain = base["four_stems"]
    shift = metrics["disagreement_vs_fixed"]
    edge = shift["four_stems"]
    return dict(
        coverage=all(v["n"] >= RULE["minimum_artists"] for pair in metrics.values() for v in pair.values()),
        gain=gain["mean"] >= RULE["baseline_gain"] and gain["lower"] > 0.,
        increment=edge["mean"] >= RULE["minimum_increment"] and edge["lower"] > 0.,
        controls=all(metrics["disagreement_vs_" + arm]["four_stems"]["mean"] > 0.
                     for arm in ("constant", "reverse_size")),
        equal_drums=base["drums"]["mean"] == base["drums"]["worst"] == 0.,
        no_stem_regression=all(base[s]["mean"] >= 0. for s in ROLES[1:]),
        retained=all(shift[s]["mean"] >= RULE["minimum_floor"] and shift[s]["worst"] >= RULE["individual_floor"]
                     for s in ROLES[1:]),
        physical=all(base[k]["worst"] >= -1.e-9 for k in KINDS[1:]),
        changed=blocks > 0 and changed > RULE["min_changed"] * blocks)


def panel(artists, group):
    if len(artists) != RULE["development"][group]:
        raise ValueError("Incomplete development set")
    strata = defaultdict(list)
    blocks = 0
    changed = {k: 0 for k in ("fixed", *METHODS)}
    for artist in artists:
        cuts = artist["cuts"]
        if len(cuts) != 2 or [c["offset"] for c in cuts] != artist["item"]["offsets"]:
            raise ValueError("Unexpected cut order")
        for cut in cuts:
            if set(cut["views"]) != set(KINDS):
                raise ValueError("Missing physical input")
            for name, view in cut["views"].items():
                validate_view(name, view)
            proofs = cut["views"]["natural"]["proofs"]
            blocks += 54
            for k in changed:
                changed[k] += proofs[k]["changed_blocks"]
        scores = {a + "_vs_" + b: control.reference.fine.artist(cuts, a, b) for a, b in PAIRS}
        strata[artist["item"]["root"]].append(scores)
    metrics, cache = {}, {}
    for a, b in PAIRS:
        key = a + "_vs_" + b
        metrics[key] = {m: summarize_cells(
            {s: [row[key][m] for row in rows if row[key][m] is not None] for s, rows in strata.items()},
            group == "studio", cache) for m in MEASURES}
    criteria = decision(metrics, changed[RULE["primary"]], blocks)
    return dict(metrics=metrics, criteria=criteria, qualifies=all(criteria.values()),
                changed=changed, blocks=blocks, physical_inputs=len(artists) * 18)


def summarize(groups):
    if set(groups) != set(RULE["development"]):
        raise ValueError("Expected both catalogues")
    tables = {g: panel(rows, g) for g, rows in groups.items()}
    return dict(panels=tables, qualifies=all(v["qualifies"] for v in tables.values()))
