"""Compare signed and magnitude-only Bass/Other covariance on the registered transfer panel."""
import numpy as np
from .bass_coherence_training import ARMS, identity, match
from .peer_readout_training import read, save, sha


def summarize(plan, rows):
    eligible = [row for row in rows if min(row["active"]) > 0]
    roots = np.asarray([row["root"] for row in eligible])
    strata = {root: np.flatnonzero(roots == root) for root in sorted({row["root"] for row in rows})}
    counts = {key: len(v) for key, v in strata.items()}
    if len(counts) != 2 or min(counts.values()) == 0:
        return {"eligible": len(eligible), "per_corpus": counts, "checks": {"coverage": False},
                "advance_to_development": False, "effects": {}}
    rng = np.random.default_rng(plan["seed"])
    draws = np.concatenate([rng.choice(v, (20000, len(v))) for v in strata.values()], axis=1)
    errors = np.asarray([row["error"] for row in eligible])
    signal = np.asarray([row["signal"] for row in eligible])[:, None]
    scores = np.clip(10*np.log10((signal+1e-12)/(errors+1e-12)), -60, 60)
    effects = {}
    for arm, reference in (("signed", "magnitude"), ("signed", "parent"), ("signed", "release"),
                           ("magnitude", "parent"), ("parent", "release")):
        i, j = ARMS.index(arm), ARMS.index(reference)
        delta = scores[:, i] - scores[:, j]
        delta[:, 5] = 10*np.log10((errors[:, i, 5]+1e-12)/(errors[:, j, 5]+1e-12))
        joint = delta[:, :2].mean(axis=1)
        row = {"mean_db": delta.mean(axis=0).tolist(), "joint_db": float(joint.mean()),
               "joint_ci95": np.percentile(joint[draws].mean(1), [2.5,97.5]).tolist(),
               "isolated_ci95": np.percentile(delta[draws,4].mean(1), [2.5,97.5]).tolist(),
               "joint_per_corpus": {k: float(joint[v].mean()) for k,v in strata.items()}}
        for metric in ("boundary", "high_frequency"):
            power = np.asarray([r[metric] for r in eligible])
            row[metric + "_error_db"] = (10*np.log10((power[:,i]+1e-12)/(power[:,j]+1e-12))).mean(axis=0).tolist()
        effects[arm+"_minus_"+reference] = row
    primary = effects["signed_minus_magnitude"]
    parent = effects["signed_minus_parent"]
    means = parent["mean_db"]
    release = effects["signed_minus_release"]["mean_db"]
    checks = {
        "coverage": min(counts.values()) >= 8,
        "matched_joint": primary["joint_db"] >= .025 and primary["joint_ci95"][0] > 0,
        "matched_per_corpus": min(primary["joint_per_corpus"].values()) > 0,
        "ordinary_parent": min(means[:2]) > 0 and parent["joint_db"] >= .05 and parent["joint_ci95"][0] > 0,
        "quiet": min(means[2:4]) >= -.10,
        "isolated": means[4] >= -.10,
        "absent": means[5] <= .25,
        "boundary": max(parent["boundary_error_db"]) <= .25,
        "high_frequency": max(parent["high_frequency_error_db"]) <= .10,
        "release_stems": min(release[:2]) >= .05,
    }
    return {"eligible": len(eligible), "per_corpus": counts, "effects": effects, "checks": checks,
            "advance_to_development": all(checks.values())}


def report(plan, digest, output, device):
    files, rows = {}, []
    weight_sha = sha(output/"weights.json")
    for i, item in enumerate(plan["transfer"]):
        path = output/"transfer"/device/f"{i:03d}.json"
        row = read(path)
        match(row, identity(item, digest, device) | {"weights_sha256": weight_sha})
        files[path.name] = sha(path)
        rows.append(row)
    result = summarize(plan, rows) | {"plan_sha256": digest, "weights_sha256": weight_sha, "device": device,
                                     "artist_files": files, "metric_order": ["Bass", "Other", "quiet Bass",
                                     "quiet Other", "isolated Bass", "absent output level"]}
    save(output/("result-"+device+".json"), result)
    return result
