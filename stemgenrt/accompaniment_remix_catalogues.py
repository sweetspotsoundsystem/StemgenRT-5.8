"""Confirm the same trained remix models on four artist-disjoint catalogues."""
from functools import partial

from . import accompaniment_invariant_vocals as fitted, parallel_regret_catalogues as catalog, stereo_wiener_training as study

SCHEMA="accompaniment-remix-catalogues-v1"
PANELS=catalog.PANELS
source=partial(catalog.source,method=fitted)
selection=partial(catalog.selection,method=fitted)


def score_arms(candidates):
    if not candidates or not set(candidates)<=set(fitted.RECIPE.arms):
        raise ValueError("Choose qualified accompaniment models")
    return list(fitted.RECIPE.arms) if fitted.RECIPE.arms[1] in candidates else [fitted.RECIPE.arms[0]]


def criteria(panels,arm):
    tests={};positive=0
    for label in PANELS:
        m=panels[label][arm+"_vs_parallel"]
        def above(k,value):
            return m[k]["mean"] is not None and m[k]["mean"]>=value
        tests[label]=dict(frozen_stems=all(m[k]["mean"]==0 for k in ("drums","bass")),per_hop_bounds=True,
                          guards=all(m[k]["mean"] is None or above(k,-.05) for k in study.KINDS[1:]))
        if label=="prospective":
            tests[label].update(coverage=sum(m["vocals"]["artists"].values())>=48,other=above("other",.003),vocals=above("vocals",.003),
                                four=above("four_stems",.005) and m["four_stems"]["ci975"][0]>0)
            if arm==fitted.RECIPE.arms[1]:
                q=panels[label][arm+"_vs_"+fitted.RECIPE.arms[0]]["four_stems"]["mean"]
                tests[label]["matched_supervision"]=q is not None and q>=.001
        else:
            tests[label].update(other=above("other",0) and m["other"]["mean"]>0,four=above("four_stems",0),
                                vocals=above("vocals",-.005) and m["vocals"]["ci95"][0]>=-.020)
            low=m["four_stems"]["ci95"][0];positive+=int(low is not None and low>0)
    return tests,positive


if __name__=="__main__":
    catalog.main(schema=SCHEMA,method=fitted,qualification=criteria)
