"""Compare protected gain and phase-aware masks by paired, simultaneous artist intervals."""
import numpy as np
from . import context_readout_evaluation as context, spectral_readout as method
from .bass_vocal_evaluation import METRICS, effects
from .spectral_readout_training import parent_audio
from .peer_readout_training import allowed, read, save, sha

PAIRS = (("gain", "parent"), ("phase", "parent"), ("phase", "gain"), ("gain", "haar"),
         ("phase", "haar"), ("gain", "context"), ("phase", "context"))


def collect(plan, digest, out, models, panel):
    context.collect(plan, digest, out, models, panel, method=method, extended_parents=parent_audio,
                    previous_roles=(("haar", "haar"), ("context", "context")))


def contrasts(rows, pools, seed, pairs=PAIRS):
    rng = np.random.default_rng(seed)
    draws = np.column_stack([rng.choice(indices, (20000, len(indices))) for indices in pools.values()])
    results, samples, centers = {}, [], []
    for first, second in pairs:
        values = np.asarray([effects(row, first, second) for row in rows])
        ordinary = np.column_stack((values[:, :3], values[:, :3].mean(1)))
        means = ordinary[draws].mean(1)
        centers.append(ordinary.mean(0))
        samples.append(means)
        results[first + "_minus_" + second] = {
            "mean_db": values.mean(0).tolist(),
            "per_corpus": {k: values[ix].mean(0).tolist() for k, ix in pools.items()},
            "ci95_bass_vocal_other_joint": np.quantile(means, [.025, .975], axis=0).tolist()}
    draws = np.stack(samples, axis=1)
    centers = np.stack(centers)
    deviation = draws.std(0, ddof=1)
    standardized = (draws - centers) / np.where(deviation > 0, deviation, 1.)
    critical = float(np.quantile(abs(standardized).max((1, 2)), .95))
    for i, row in enumerate(results.values()):
        row["simultaneous_bass_vocal_other_joint"] = [v.tolist() for v in (
            centers[i] - critical * deviation[i], centers[i] + critical * deviation[i])]
    return results, critical


def checks(panel, arm, estimates, coverage):
    if not estimates:
        return {"coverage": False}
    main = estimates[arm + "_minus_parent"]
    m = main["mean_db"]
    result = {"coverage": coverage,
              "ordinary": min(m[:3]) > 0 and (panel != "transfer" or (m[0] + m[1]) / 2 >= .04 and m[2] >= .03),
              "quiet": m[3] >= -.05, "isolated": min(m[4:6]) >= -.10,
              "absent": max(m[6:8]) <= .25, "boundary_high": max(m[8:]) <= .10}
    if panel != "fresh":
        result["confidence"] = min(main["simultaneous_bass_vocal_other_joint"][0][2:]) > 0
        result["both_corpora"] = all(sum(v[:3]) > 0 for v in main["per_corpus"].values())
        for alternative in ("haar", "context", *(("gain",) if arm == "phase" else ())):
            delta = estimates[arm + "_minus_" + alternative]
            result["better_than_" + alternative] = delta["mean_db"][2] > 0 and delta["simultaneous_bass_vocal_other_joint"][0][3] > 0
    return result


def report(plan, digest, out, *, pairs=PAIRS, arms=method.RECIPE.arms, criterion=checks):
    endpoint = sha(out / "endpoint.json")
    files, panels = {}, {}
    for panel in ("transfer", "development", "fresh"):
        rows = []
        for i, item in enumerate(plan[panel]):
            allowed(plan)
            f = out / panel / "cuda" / f"{i:03}.json"
            row = read(f)
            if any(row.get(k) != v for k, v in dict(item, plan_sha256=digest, endpoint_sha256=endpoint, device="cuda").items()):
                raise ValueError("Changed spectral assessment artist or endpoint")
            files[panel + "/" + f.name] = sha(f)
            if min(row["active"]) > 0:
                rows.append(row)
        pools = {key: np.flatnonzero([r["root"] == key for r in rows]) for key in sorted({r["root"] for r in plan[panel]})}
        counts = {k: len(v) for k, v in pools.items()}
        minimum = min(counts.values())
        coverage = minimum >= {"transfer": 8, "development": 10, "fresh": 1}[panel] and (panel != "fresh" or len(rows) >= 8)
        estimates, critical = contrasts(rows, pools, plan["seed"], pairs) if minimum else ({}, None)
        panels[panel] = {"active": len(rows), "counts": counts, "effects": estimates, "simultaneous_critical": critical,
                         "checks": {arm: criterion(panel, arm, estimates, coverage) for arm in arms}}
    qualifies = {arm: all(all(v["checks"][arm].values()) for v in panels.values()) for arm in arms}
    chosen = next((arm for arm in reversed(arms) if qualifies[arm]), None)
    save(out / "result-cuda.json", dict(plan_sha256=digest, endpoint_sha256=endpoint, device="cuda", metrics=list(METRICS),
                                       panels=panels, files=files, qualifies=qualifies, selected=chosen))
