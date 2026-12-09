"""Confirm mixed-domain remix training on five established complete-artist panels."""
from . import commercial_remix_domain_training as fitted, layer_remix_catalogues as layer
from . import parallel_regret_catalogues as catalog, parallel_residual_vocals as early, stereo_wiener_training as study

SCHEMA = "commercial-domain-catalogues-v1"
PANELS = layer.PANELS
REFERENCES = ("parallel", fitted.INCUMBENT)


def source(plan, *, method=fitted):
    src = catalog.source(plan, method=method, screened_arms=(method.RECIPE.arms[1],))
    if plan["continued_source"] != src["continued_source"] or plan["score_arms"] != list(method.RECIPE.arms):
        raise ValueError("A commercial or studio control changed")
    method.previous(src)
    return src


def selection(p, peers, device, *, method=fitted, references=None):
    src = source(p, method=method)
    ref, earlier = p["continuation"], src["shrinkage"]
    models = method.donors(src, ref["plan_sha256"], peers, ref["checkpoint"], ref["checkpoint_sha256"])
    knots = early.load_settings(method.previous(src), earlier["checkpoint"], earlier["checkpoint_sha256"], device)
    baseline = ("parallel", method.INCUMBENT) if references is None else references
    return {k:models[k] for k in (*baseline,*p["score_arms"])}, knots


def criteria(panels, arm, *, method=fitted, labels=PANELS):
    if arm != method.RECIPE.arms[1]:
        raise ValueError("Only the mixed-domain candidate can advance")
    tests = {}
    positive = 0
    meets = layer.meets
    for label in labels:
        tab = panels[label]
        joint = tab[arm+"_vs_"+method.INCUMBENT]
        original = tab[arm+"_vs_parallel"]
        v = joint["vocals"]
        row = dict(original_four=meets(original,"four_stems",.004) and original["four_stems"]["ci95"][0]>0,
                   original_other=meets(original,"other",.020) and original["other"]["ci95"][0]>0,
                   original_vocals=meets(original,"vocals",-.005) and original["vocals"]["ci95"][0]>=-.020,
                   guards=all(joint[k]["mean"] is None or meets(joint,k,-.05) for k in study.KINDS[1:]),
                   stems=joint["drums"]["mean"]==joint["bass"]["mean"]==0.,per_hop_bounds=True)
        if label=="reference_level":
            control=tab[arm+"_vs_"+method.RECIPE.arms[0]]
            low=v["by_stratum"].get("lower_vocal_level")
            row.update(coverage=all(v["artists"].get(k,0)>=48 for k in ("lower_vocal_level","higher_vocal_level")),
                       four=meets(joint,"four_stems",.004) and joint["four_stems"]["ci95"][0]>0,
                       other=meets(joint,"other",.015) and joint["other"]["ci95"][0]>0,
                       vocals=meets(joint,"vocals",.002) and v["ci95"][0]>=-.005,lower_vocals=low is not None and low>=-.005,
                       studio_control=meets(control,"other",.010) and meets(control,"four_stems",.003) and meets(control,"vocals",0))
        elif label=="external":
            row.update(four=meets(joint,"four_stems",-.003),other=meets(joint,"other",-.010),vocals=meets(joint,"vocals",-.005))
        else:
            row.update(four=meets(joint,"four_stems",0),other=meets(joint,"other",0),
                       vocals=meets(joint,"vocals",-.005) and v["ci95"][0]>=-.020)
            lower=joint["four_stems"]["ci95"][0]
            positive+=int(lower is not None and lower>0)
        tests[label]=row
    return tests,positive


if __name__=="__main__":
    catalog.main(schema=SCHEMA,method=fitted,qualification=criteria,references=REFERENCES,authenticate=source,
                 models_for=selection,labels=PANELS,count_key="commercial_replications_with_positive_four_stem_interval")
