"""Paired artist-level checks for an optional fixed-Drums offline correction."""
from collections import defaultdict
import math
import numpy as np

from . import inward_protection_evaluation as reference
from . import fixed_drums_protection as protection

SCHEMA = "fixed-drums-offline-v1"
SEED = 20261631
GROUPS = {"studio": 40, "commercial": 64}
ROLES = ("drums", "bass", "vocals", "other")
KINDS = ("natural",) + tuple(s + "_" + m for s in ROLES for m in ("solo", "absent"))
FROZEN = ("released", "raw", "legacy", "inward")
MODES = ("after", "unrepaired", "fixed")
KEYS = ("four_stems", *ROLES, *KINDS[1:])
PAIRS = (("inward", "released"), ("raw", "released"), ("after", "released"),
         ("unrepaired", "released"), ("fixed", "released"), ("fixed", "inward"),
         ("fixed", "after"), ("fixed", "unrepaired"))
RULE = dict(modes=list(MODES), kinds=list(KINDS), groups=GROUPS, cuts=2, frames=55296, block=1024,
            sum_fractions=list(protection.SUM_FRACTIONS), repetitions=20000, bootstrap_seed=SEED,
            min_artists=20, minimum_gain=.010, minimum_edge=-.001, minimum_lower=-.003,
            stem_mean_floor=-.003, stem_loss_limit=-.05, old_guard_floor=-1.e-9,
            minimum_changed=.05, exact_drums=True, replay_inputs=18, deployment_qualified=False)


def _energy(a):
    return type(a) in (int, float) and math.isfinite(a) and a >= 0.


def _digest(a):
    return isinstance(a, str) and len(a) == 64 and all(c in "0123456789abcdef" for c in a)


def validate(kind, view):
    if (kind not in KINDS or view["frames"] != RULE["frames"] or view["exact_residual"] is not True
            or set(view["hashes"]) != set(FROZEN + MODES) or not all(_digest(h) for h in view["hashes"].values())
            or set(view["errors"]) != set(FROZEN + MODES) or set(view["proofs"]) != set(MODES)
            or not _energy(view["mix_energy"])):
        raise ValueError("Invalid fixed-Drums recording")
    for values in (view["target_energy"], *view["errors"].values()):
        if not isinstance(values, list) or len(values) != 4 or not all(_energy(x) for x in values):
            raise ValueError("Invalid four-source error or power")
    fixed = view["drum_hashes"]
    if (set(fixed) != {"released", *MODES} or not _digest(fixed["released"])
            or len(set(fixed.values())) != 1 or view["unchanged_accepted_blocks"] is not True):
        raise ValueError("Changed protected Drums or a previously accepted block")
    old = view["errors"]["released"]
    for tag in MODES:
        proof = view["proofs"][tag]
        if (set(proof) != {"blocks", "changed_blocks", "source_inequalities", "violations"}
                or any(type(n) is not int for n in proof.values())
                or proof["blocks"] != 54 or proof["source_inequalities"] != 432
                or proof["violations"] != 0 or not 0 <= proof["changed_blocks"] <= 54):
            raise ValueError("Incomplete protection certificate")
        new = view["errors"][tag]
        if new[0] != old[0]:
            raise ValueError("Drums error differs from the released output")
        if kind != "natural":
            i = ROLES.index(kind.split("_")[0])
            if new[i] > old[i] + 1.e-11 * max(1., old[i]):
                raise ValueError("Increased solo or missing-source error")
    n = view["recovered_blocks"]
    if (type(n) is not int or n < 0 or n > 54 or n != view["proofs"]["fixed"]["changed_blocks"]
            - view["proofs"]["unrepaired"]["changed_blocks"]
            or (n == 0) != (view["hashes"]["fixed"] == view["hashes"]["unrepaired"])):
        raise ValueError("Inconsistent count of changed fallback blocks")


def _measure(leaves, equal, draws):
    group_counts = {s: len(scores) for s, scores in sorted(leaves.items())}
    n = sum(group_counts.values())
    if not n or not all(group_counts.values()):
        return dict(counts=group_counts, n=n, mean=None, lower=None, upper=None, worst=None, wins=0)
    strata = [np.asarray(leaves[k], dtype=np.float64) for k in sorted(leaves)]
    sizes = tuple(map(len, strata))
    if sizes not in draws:
        rng = np.random.default_rng(SEED)
        draws[sizes] = [rng.integers(s, size=(RULE["repetitions"], s)) for s in sizes]
    weights = np.ones(len(sizes)) if equal else np.asarray(sizes)
    resampled = [v[idx].mean(1) for v, idx in zip(strata, draws[sizes], strict=True)]
    lo, hi = np.quantile(np.average(resampled, axis=0, weights=weights), [.025, .975])
    return dict(counts=group_counts, n=n, mean=float(np.average([v.mean() for v in strata], weights=weights)),
                lower=float(lo), upper=float(hi), worst=min(float(v.min()) for v in strata),
                wins=sum(int((v > 0).sum()) for v in strata))


def decision(table, changed, blocks):
    base = table["fixed_vs_released"]
    vs = table["fixed_vs_inward"]
    rows = [*base.values(), *vs.values()]
    enough = all(v["n"] >= RULE["min_artists"] and v["mean"] is not None for v in rows)
    four = base["four_stems"]
    diff = vs["four_stems"]
    return dict(
        coverage=enough,
        gain=enough and four["mean"] >= RULE["minimum_gain"] and four["lower"] > 0.,
        stems=enough and base["drums"]["mean"] == 0. and min(base[s]["mean"] for s in ROLES[1:]) >= 0.,
        physical=enough and min(base[k]["worst"] for k in KINDS[1:]) >= RULE["old_guard_floor"],
        retention=enough and diff["mean"] >= RULE["minimum_edge"] and diff["lower"] >= RULE["minimum_lower"],
        distribution=enough and all(vs[s]["mean"] >= RULE["stem_mean_floor"] and
                                    vs[s]["worst"] >= RULE["stem_loss_limit"] for s in ROLES[1:]),
        changed=blocks > 0 and changed > RULE["minimum_changed"] * blocks)


def panel(artists, equal):
    strata = defaultdict(list)
    changed = blocks = recovered = total = 0
    losses = {k: 0 for k in ("inward", "after", "unrepaired", "fixed")}
    for artist in artists:
        cuts = artist["cuts"]
        if len(cuts) != 2 or [c["offset"] for c in cuts] != artist["item"]["offsets"]:
            raise ValueError("Wrong cuts or order")
        for cut in cuts:
            if set(cut["views"]) != set(KINDS):
                raise ValueError("Incomplete physical views")
            for k, v in cut["views"].items():
                validate(k, v)
                total += 1
                recovered += v["recovered_blocks"]
                if k == "natural":
                    proof = v["proofs"]["fixed"]
                    blocks += proof["blocks"]
                    changed += proof["changed_blocks"]
        row = {a + "_vs_" + b: reference.fine.artist(cuts, a, b) for a, b in PAIRS}
        for name in losses:
            d = row[name + "_vs_released"]
            if d["four_stems"] is not None:
                losses[name] += int(any(d[k] < 0. for k in ROLES))
        strata[artist["item"]["root"]].append(row)
    if not strata:
        raise ValueError("Empty comparison")
    tables = {}
    draws = {}
    for a, b in PAIRS:
        name = a + "_vs_" + b
        tables[name] = {k: _measure({s: [row[name][k] for row in rows if row[name][k] is not None]
                                    for s, rows in strata.items()}, equal, draws) for k in KEYS}
    conditions = decision(tables, changed, blocks)
    return dict(metrics=tables, criteria=conditions, qualifies=all(conditions.values()), physical_inputs=total,
                losses=losses, recovered=recovered, natural_blocks=blocks, natural_changed=changed)


def summarize(groups):
    if {k:len(v) for k, v in groups.items()} != GROUPS:
        raise ValueError("Missing artists")
    panels = {k:panel(v, k == "studio") for k, v in groups.items()}
    return dict(panels=panels, qualifies=all(item["qualifies"] for item in panels.values()))
