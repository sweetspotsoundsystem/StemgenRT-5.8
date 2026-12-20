"""Test transfer-qualified vocal layer training on five catalogues with archived controls."""
from . import parallel_regret_catalogues as catalog, parallel_residual_vocals as early
from . import remix_vocal_layer_training as fitted, stereo_wiener_training as study

SCHEMA = "layer-remix-catalogues-v1"
PANELS = ("reference_level", *catalog.PANELS)
REFERENCES = ("parallel", fitted.INCUMBENT)


def source(p, *, method=fitted):
    src = catalog.source(p, method=method)
    if p["continued_source"] != src["continued_source"] or p["score_arms"] != p["candidates"]:
        raise ValueError("Changed joint control or qualified layer-specific candidate")
    fitted.previous(src)
    return src


def selection(p, peers, device, *, method=fitted):
    src = source(p, method=method)
    ref, earlier = p["continuation"], src["shrinkage"]
    models = fitted.donors(src, ref["plan_sha256"], peers, ref["checkpoint"], ref["checkpoint_sha256"])
    settings = early.load_settings(fitted.previous(src), earlier["checkpoint"], earlier["checkpoint_sha256"], device)
    return {k: models[k] for k in (*REFERENCES, *p["score_arms"])}, settings


def meets(table, key, minimum):
    return table[key]["mean"] is not None and table[key]["mean"] >= minimum


def criteria(panels, arm):
    tests = {}
    positive = 0
    for label in PANELS:
        tab = panels[label]
        joint = tab[arm + "_vs_" + fitted.INCUMBENT]
        original = tab[arm + "_vs_parallel"]
        by_stem = dict(
            original_other=meets(original, "other", .020) and original["other"]["ci95"][0] > 0,
            original_four=meets(original, "four_stems", .005) and original["four_stems"]["ci95"][0] > 0,
            original_vocals=meets(original, "vocals", -.005) and original["vocals"]["ci95"][0] >= -.020,
            other=meets(joint, "other", -.010),
            guards=all(joint[k]["mean"] is None or meets(joint,k,-.05) for k in study.KINDS[1:]),
            stems=joint["drums"]["mean"] == joint["bass"]["mean"] == 0, per_hop_bounds=True,
        )
        voice = joint["vocals"]
        if label == "reference_level":
            low = voice["by_stratum"].get("lower_vocal_level")
            by_stem.update(
                coverage=all(voice["artists"].get(k,0) >= 48 for k in ("lower_vocal_level","higher_vocal_level")),
                vocals=meets(joint,"vocals",.003) and voice["ci975"][0] > 0,
                lower_half=low is not None and low >= 0,
                four=meets(joint,"four_stems",0) and joint["four_stems"]["ci95"][0] >= -.002,
            )
        else:
            by_stem.update(vocals=meets(joint,"vocals",-.003) and voice["ci95"][0] >= -.015,
                           four=meets(joint,"four_stems",-.002))
            positive += int(voice["ci95"][0] is not None and voice["ci95"][0] > 0)
        tests[label] = by_stem
    return tests, positive


if __name__ == "__main__":
    catalog.main(schema=SCHEMA, method=fitted, qualification=criteria, references=REFERENCES,
                 authenticate=source, models_for=selection, labels=PANELS,
                 count_key="earlier_catalogues_with_positive_vocal_interval")
