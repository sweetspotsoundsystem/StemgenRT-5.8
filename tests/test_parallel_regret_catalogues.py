from copy import deepcopy

from stemgenrt.parallel_regret_catalogues import PANELS,criteria
from stemgenrt.stereo_wiener_training import KINDS


def test_confirmation_requires_paired_gains_on_new_and_existing_catalogues():
    metrics={k:dict(mean=.05,ci95=[.02,.08],ci975=[.01,.09],artists={"root":80})
             for k in ("vocals","other","four_stems",*KINDS[1:])}
    metrics.update({k:dict(mean=0,ci95=[0,0],ci975=[0,0],artists={"root":80}) for k in ("drums","bass")})
    tabs={lab:{k:deepcopy(metrics) for k in ("x_vs_teacher","x_vs_parallel")} for lab in PANELS}
    checks,n=criteria(tabs,"x")
    assert n==3 and all(all(x.values()) for x in checks.values())
    tabs["prospective"]["x_vs_parallel"]["vocals"]["artists"]["root"]=47
    tabs["external"]["x_vs_parallel"]["four_stems"]["ci975"][0]=0
    checks,n=criteria(tabs,"x")
    assert n==2 and not checks["prospective"]["vocal_coverage"]
