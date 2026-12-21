from copy import deepcopy

from stemgenrt import continued_remix_catalogues as study, stereo_wiener_training as metrics


def test_continuation_uses_trained_reference_and_checks_relative_vocal_performance():
    natural,remix=study.fitted.RECIPE.arms
    assert study.score_arms([remix])==[natural,remix]
    assert study.score_arms([natural])==[natural]
    tab={k:dict(mean=.015,ci95=[.001,.03],ci975=[.0001,.04],artists={"source":60})
         for k in ("four_stems","vocals","other",*metrics.KINDS[1:])}
    tab["drums"]=tab["bass"]={"mean":0.}
    cells={p:{remix+"_vs_trained_remix":deepcopy(tab),remix+"_vs_"+natural:deepcopy(tab)} for p in study.PANELS}
    checks,n=study.criteria(cells,remix)
    assert n==3 and all(all(v.values()) for v in checks.values())
    cells["prospective"][remix+"_vs_"+natural]["vocals"]["mean"]=-.002
    cells["external"][remix+"_vs_trained_remix"]["four_stems"]["ci95"][0]=0
    checks,n=study.criteria(cells,remix)
    assert n==2 and not checks["prospective"]["matched_natural"]
