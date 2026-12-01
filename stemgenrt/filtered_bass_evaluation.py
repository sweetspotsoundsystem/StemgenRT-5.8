"""Reconstruct treatment effects, paired artist intervals, and causal-filter decision rules."""
import numpy as np
from .filtered_bass_training import ROLES, PANELS
from .peer_readout_training import read, sha, save


def compare_panel(plan, rows):
    active = [row for row in rows if min(row["active"]) > 0]
    roots = np.asarray([row["root"] for row in active])
    strata = {name: np.flatnonzero(roots == name) for name in sorted({row["root"] for row in rows})}
    if len(strata) != 2 or min(map(len, strata.values())) == 0:
        raise ValueError("Both corpora need artists with active Bass and Other")

    rng = np.random.default_rng(plan["seed"])
    draws = np.concatenate([rng.choice(indices, (20000, len(indices))) for indices in strata.values()], axis=1)
    errors = np.asarray([row["error"] for row in active])
    signal = np.asarray([row["signal"] for row in active])[:, None]
    scores = np.clip(10 * np.log10((signal + 1e-12) / (errors + 1e-12)), -60, 60)
    energy = {name: np.asarray([row[name] for row in active])
              for name in ("boundary", "derivative", "high_frequency")}

    def interval(per_artist):
        return np.percentile(per_artist[draws].mean(axis=1), [2.5, 97.5]).tolist()

    comparisons = (("filtered", "parent"), ("filtered", "smooth"), ("filtered", "abrupt"),
                   ("filtered", "release"), ("smooth", "parent"), ("abrupt", "parent"), ("parent", "release"))
    effects = {}
    for arm, baseline in comparisons:
        i, j = ROLES.index(arm), ROLES.index(baseline)
        changes = scores[:, i] - scores[:, j]
        # Target-absent level is the ratio of output powers. Lower is better.
        changes[:, 5] = 10 * np.log10((errors[:, i, 5] + 1e-12) / (errors[:, j, 5] + 1e-12))
        joint = changes[:, :2].mean(axis=1)
        effect = {"mean_db": changes.mean(axis=0).tolist(), "joint_mean_db": float(joint.mean()),
                  "joint_ci95": interval(joint), "isolated_ci95": interval(changes[:, 4]),
                  "per_corpus": {key: changes[index].mean(axis=0).tolist() for key, index in strata.items()}}
        for name, values in energy.items():
            error_change = 10 * np.log10((values[:, i] + 1e-12) / (values[:, j] + 1e-12))
            effect[name + "_error_change_db"] = error_change.mean(axis=0).tolist()
            if name != "derivative":
                effect[name + "_bass_reduction_ci95"] = interval(-error_change[:, 0])
        effects[arm + "_minus_" + baseline] = effect

    parent = effects["filtered_minus_parent"]
    means = parent["mean_db"]
    release = effects["filtered_minus_release"]["mean_db"]
    checks = {
        "coverage": min(map(len, strata.values())) >= 8,
        "solo": means[4] >= .40 and parent["isolated_ci95"][0] > 0,
        "ordinary": min(means[:2]) >= -.03 and parent["joint_mean_db"] >= -.02,
        "quiet": min(means[2:4]) >= -.10,
        "absent": means[5] <= .25,
        "boundaries": max(parent["boundary_error_change_db"]) <= .25,
        "all_sample_differences": max(parent["derivative_error_change_db"]) <= .10,
        "high_frequency": max(parent["high_frequency_error_change_db"]) <= .10,
        "release_ordinary": min(release[:2]) >= .05,
        "release_solo": release[4] >= -.10,
        "release_absent": release[5] <= .50,
        "improves_high_band": effects["filtered_minus_smooth"]["high_frequency_bass_reduction_ci95"][0] > 0,
        "improves_seams": effects["filtered_minus_abrupt"]["boundary_bass_reduction_ci95"][0] > 0,
    }
    return {"n": len(active), "per_corpus": {k: len(v) for k, v in strata.items()},
            "effects": effects, "checks": checks, "pass": all(checks.values())}


def report(plan, digest, directory, device):
    panels, files = {}, {}
    for name in PANELS:
        rows = []
        for i, item in enumerate(plan[name]):
            path = directory / device / name / f"{i:03d}.json"
            row = read(path)
            if (row["plan_sha256"] != digest or row["device"] != device or row["weights_sha256"] != plan["weights_sha256"]
                    or any(row[k] != item[k] for k in ("artist", "root", "id", "offsets"))):
                raise ValueError("Unexpected scored artist or fitted model")
            files[name + "/" + path.name] = sha(path)
            rows.append(row)
        panels[name] = compare_panel(plan, rows)
    result = {"plan_sha256": digest, "weights_sha256": plan["weights_sha256"], "device": device, "files": files,
              "panels": panels, "meets_quality_criteria": all(r["pass"] for r in panels.values())}
    save(directory / device / "result.json", result)
    return result
