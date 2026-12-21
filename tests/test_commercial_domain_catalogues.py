from copy import deepcopy

from stemgenrt import commercial_domain_catalogues as study
from stemgenrt.stereo_wiener_training import KINDS


def test_domain_confirmation_distinguishes_studio_guard_and_commercial_replication():
    arm="commercial_mix"
    metric={"mean":.031,"ci95":[.01,.05],"artists":{"higher_vocal_level":64,"lower_vocal_level":64},
            "by_stratum":{"lower_vocal_level":0.}}
    tab={k:deepcopy(metric) for k in (*KINDS[1:],"vocals","other","four_stems")}
    tab["drums"]=tab["bass"]={"mean":0}
    panels={label:{arm+"_vs_"+base:deepcopy(tab) for base in ("parallel","studio_replay","trained_remix")} for label in study.PANELS}
    result,n=study.criteria(panels,arm)
    assert n==3 and all(all(row.values()) for row in result.values())
    panels["external"][arm+"_vs_trained_remix"]["four_stems"]["mean"]=-.002
    panels["prospective"][arm+"_vs_trained_remix"]["four_stems"]["ci95"][0]=0
    panels["reference_level"][arm+"_vs_studio_replay"]["vocals"]["mean"]=-.001
    result,n=study.criteria(panels,arm)
    assert n==2 and result["external"]["four"] and not result["reference_level"]["studio_control"]
