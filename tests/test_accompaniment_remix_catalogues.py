from copy import deepcopy

from stemgenrt import accompaniment_remix_catalogues as catalogue, stereo_wiener_training as study


def test_only_qualified_arms_can_be_confirmed_but_invariance_always_scores_its_training_control():
    a,b=catalogue.fitted.RECIPE.arms
    assert catalogue.score_arms([a])==[a] and catalogue.score_arms([b])==[a,b]
    metrics={k:dict(mean=.025,ci95=[.01,.04],ci975=[.005,.045],artists={"main":90})
             for k in ("other","vocals","four_stems",*study.KINDS[1:])}
    metrics.update({k:dict(mean=0.,ci95=[0.,0.],ci975=[0.,0.]) for k in ("drums","bass")})
    tabs={label:{b+"_vs_parallel":deepcopy(metrics),b+"_vs_"+a:deepcopy(metrics)} for label in catalogue.PANELS}
    checks,n=catalogue.criteria(tabs,b)
    assert n==3 and all(all(values.values()) for values in checks.values())
    tabs["prospective"][b+"_vs_"+a]["four_stems"]["mean"]=0.
    tabs["curated"][b+"_vs_parallel"]["four_stems"]["ci95"][0]=0.
    checks,n=catalogue.criteria(tabs,b)
    assert n==2 and not checks["prospective"]["matched_supervision"]
