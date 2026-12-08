"""Confirm further vocal practice against the trained remix incumbent on four catalogue groups."""
from . import continued_accompaniment_vocals as fitted, parallel_regret_catalogues as catalog
from . import parallel_residual_vocals as early, stereo_wiener_training as study

SCHEMA="continued-remix-catalogues-v1"
PANELS=catalog.PANELS
REFERENCES=("parallel",fitted.INCUMBENT)


def score_arms(candidates):
    if not candidates or not set(candidates)<=set(fitted.RECIPE.arms):
        raise ValueError("Choose transfer-qualified vocal continuations")
    return list(fitted.RECIPE.arms) if fitted.RECIPE.arms[1] in candidates else [fitted.RECIPE.arms[0]]


def source(p,*,method=fitted):
    src=catalog.source(p,method=method)
    if p["continued_source"]!=src["continued_source"] or p["score_arms"]!=score_arms(p["candidates"]):
        raise ValueError("Trained starting weights or matched comparator changed")
    fitted.previous(src)
    return src


def selection(p,peers,device,*,method=fitted):
    src=source(p,method=method);ref=p["continuation"];sr=src["shrinkage"]
    models=fitted.donors(src,ref["plan_sha256"],peers,ref["checkpoint"],ref["checkpoint_sha256"])
    knots=early.load_settings(fitted.previous(src),sr["checkpoint"],sr["checkpoint_sha256"],device)
    return {k:models[k] for k in (*REFERENCES,*p["score_arms"])},knots


def criteria(panels,arm):
    tests={};positive=0
    for label in PANELS:
        m=panels[label][arm+"_vs_"+fitted.INCUMBENT]
        def ge(k,v):
            return m[k]["mean"] is not None and m[k]["mean"]>=v
        tests[label]=dict(stems=m["drums"]["mean"]==m["bass"]["mean"]==0,per_hop_bounds=True,
                          guards=all(m[k]["mean"] is None or ge(k,-.05) for k in study.KINDS[1:]))
        if label=="prospective":
            tests[label].update(coverage=sum(m["vocals"]["artists"].values())>=48,four=ge("four_stems",.003) and m["four_stems"]["ci975"][0]>0,
                                vocals=ge("vocals",.002),other=ge("other",.003))
            if arm==fitted.RECIPE.arms[1]:
                t=panels[label][arm+"_vs_"+fitted.RECIPE.arms[0]]
                tests[label]["matched_natural"]=(t["four_stems"]["mean"] is not None and t["four_stems"]["mean"]>=.001
                                                 and t["vocals"]["mean"] is not None and t["vocals"]["mean"]>=-.001)
        else:
            tests[label].update(four=ge("four_stems",0),other=ge("other",0),vocals=ge("vocals",-.005) and m["vocals"]["ci95"][0]>=-.020)
            lower=m["four_stems"]["ci95"][0];positive+=int(lower is not None and lower>0)
    return tests,positive


if __name__=="__main__":
    catalog.main(schema=SCHEMA,method=fitted,qualification=criteria,references=REFERENCES,authenticate=source,models_for=selection)
