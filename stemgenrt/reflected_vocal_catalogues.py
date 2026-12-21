"""Test the fixed reflected vocal model on three additional catalogues."""
from . import balanced_residual_vocal_target as balanced
from . import parallel_regret_catalogues as catalogue
from . import reflected_vocal_update as fitted
from . import stereo_wiener_training as study
from . import vocal_correction_shrinkage as shrink
from .layer_remix_catalogues import meets
from .peer_readout_training import read, sha


SCHEMA = "reflected-vocal-catalogues-v1"
PANELS = ("curated", "additional", "external")
REFERENCES = ("parallel", "joint", "ordinary")


def source(plan, *, method=fitted):
    ref = plan["continuation"]
    if any(sha(ref[k]) != ref[k+"_sha256"] for k in ("plan","checkpoint","result","native")):
        raise ValueError("The reflected endpoint or its evidence changed")
    prior = read(ref["plan"])
    result, native = read(ref["result"]), read(ref["native"])
    if (prior["schema"] != method.SCHEMA or ref["plan_sha256"] != result["plan_sha256"]
            or ref["plan_sha256"] != native["plan_sha256"] or native["preroll_samples"] != 256 or not native["exact_residual"]
            or result["qualified_arms"] != {"reflected": True} or plan["score_arms"] != plan["candidates"] or plan["candidates"] != ["reflected"]
            or tuple(plan["assessments"]) != PANELS or any(plan[k] != prior[k] for k in ("peers","teacher","early_source","shrinkage","training_runtime"))):
        raise ValueError("The additional catalogues require the qualified fixed reflection")
    return prior


def selection(plan, peers, device, *, method=fitted):
    prior = source(plan, method=method)
    ref = plan["continuation"]
    models = method.load(prior, ref["plan_sha256"], peers, ref["checkpoint"], ref["checkpoint_sha256"])
    base = method.source(prior)
    voices = {"parallel": ("parallel", shrink.source(balanced.previous(base), peers))}
    voices.update({a: ("parallel", models[a]) for a in ("joint","ordinary","reflected")})
    return voices, method.settings(prior, device)


def criteria(panels, arm):
    if arm != "reflected":
        raise ValueError("Only the fixed reflection is eligible")
    criteria_by_panel = {}
    commercial_wins = 0
    for label in PANELS:
        table = panels[label]
        joint = table[arm+"_vs_joint"]
        original = table[arm+"_vs_parallel"]
        checks = dict(
            original_other=meets(original,"other",.020) and original["other"]["ci95"][0] > 0,
            original_four=meets(original,"four_stems",.004) and original["four_stems"]["ci95"][0] > 0,
            original_vocals=meets(original,"vocals",-.005) and original["vocals"]["ci95"][0] >= -.020,
            guards=all(joint[k]["mean"] is None or meets(joint,k,-.050) for k in study.KINDS[1:]),
            stems=joint["drums"]["mean"] == joint["bass"]["mean"] == 0., per_hop_bounds=True,
        )
        if label == "external":
            checks.update(vocals=meets(joint,"vocals",-.005), other=meets(joint,"other",-.010),
                          four=meets(joint,"four_stems",-.003))
        else:
            checks.update(vocals=meets(joint,"vocals",-.005) and joint["vocals"]["ci95"][0] >= -.020,
                          other=meets(joint,"other",0.), four=meets(joint,"four_stems",0.))
            lower = joint["four_stems"]["ci95"][0]
            commercial_wins += int(lower is not None and lower > 0)
        criteria_by_panel[label] = checks
    return criteria_by_panel, commercial_wins


if __name__ == "__main__":
    catalogue.main(schema=SCHEMA, method=fitted, qualification=criteria, references=REFERENCES,
                   authenticate=source, models_for=selection, labels=PANELS,
                   count_key="commercial_replications_with_positive_four_stem_interval")
