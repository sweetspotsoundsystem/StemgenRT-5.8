"""Compare artist-paired, input-normalized leakage in both directions of a stem swap."""
import math

import numpy as np

from .stem_swap import CONDITIONS, DIRECTIONS, FIELDS


def artist_scores(crossings, condition):
    totals = {}
    for name in DIRECTIONS:
        parts = [q["energy"][name][condition] for q in crossings]
        num = sum(q["samples"] for q in parts)
        e = {k: math.fsum(q[k] for q in parts) for k in FIELDS}
        if not num or min(e["changed_energy"], e["held_energy"]) / num <= 1e-5:
            return None
        def db(numerator, denominator):
            return 10 * math.log10(max(1e-24, numerator / denominator))
        totals[name] = {
            "leak_db": db(e["wrong_energy"], e["changed_energy"]),
            "held_db": db(e["wrong_energy"], e["held_energy"]),
            "changed_error_db": db(e["changed_error"], e["changed_energy"]),
            "changed_gain": e["changed_dot"] / e["changed_energy"],
        }
    return totals


def summarize(rows, seed):
    corpora = sorted({r["item"]["root"] for r in rows})
    summary = {}
    for condition in CONDITIONS:
        members = {root: [] for root in corpora}
        for row in rows:
            a = artist_scores(row["crossings"], condition)
            if a is not None:
                members[row["item"]["root"]].append(a)
        counts = {c: len(v) for c, v in members.items()}
        result = {"artists": counts}
        if all(counts.values()):
            rng = np.random.default_rng(seed)
            draws = {c: rng.integers(n, size=(20000, n)) for c, n in counts.items()}
            def interval(fn):
                d = {c: np.array([fn(v) for v in members[c]], dtype=np.float64) for c in corpora}
                means = {c: float(a.mean()) for c, a in d.items()}
                boots = np.mean([d[c][draws[c]].mean(axis=1) for c in corpora], axis=0)
                return dict(mean=float(np.mean(list(means.values()))),
                            ci95=np.quantile(boots, [.025, .975]).tolist(), corpus_means=means)
            for name in DIRECTIONS:
                result[name] = {metric: interval(lambda v: v[name][metric])
                                for metric in ("leak_db", "held_db", "changed_error_db", "changed_gain")}
            result["drums_into_bass_minus_reverse_db"] = interval(
                lambda v: v["drums_into_bass"]["leak_db"] - v["bass_into_drums"]["leak_db"])
        summary[condition] = result
    return summary


def direction(summary):
    effect = summary["whole"].get("drums_into_bass_minus_reverse_db")
    if effect is None:
        return "insufficient_active_artists"
    low, high = effect["ci95"]
    if low > 0 and min(effect["corpus_means"].values()) > 0:
        return "drums_into_bass"
    if high < 0 and max(effect["corpus_means"].values()) < 0:
        return "bass_into_drums"
    return "no_clear_direction"
