import pytest

from stemgenrt import factorial_vocal_transplant as study
from stemgenrt.stereo_wiener_training import KINDS


def test_factorial_design_uses_opposite_recurrent_and_mask_donors():
    first,second=study.CANDIDATES
    assert [study.donor_key(first,k) for k in (True,False)]==["recurrent_only","joint"]
    assert [study.donor_key(second,k) for k in (True,False)]==["joint","original"]
    with pytest.raises(ValueError):study.donor_key("original",True)


def test_both_matched_controls_must_pass():
    from copy import deepcopy
    first=study.CANDIDATES[0]
    stat={"mean":.04,"ci95":[.015,.060],"ci975":[.01,.065],"artists":{"higher_vocal_level":32,"lower_vocal_level":32},"by_stratum":{"lower_vocal_level":0.}}
    vals={k:deepcopy(stat) for k in (*KINDS[1:],"vocals","other","four_stems")}
    vals["drums"]=vals["bass"]={"mean":0.}
    t={first+"_vs_"+s:deepcopy(vals) for s in ("joint","recurrent_only","original")}
    assert all(study.criteria(t,first).values())
    t[first+"_vs_recurrent_only"]["four_stems"]["ci95"][0]=0.
    t[first+"_vs_joint"]["vocals"]["by_stratum"]["lower_vocal_level"]=-.006
    out=study.criteria(t,first);assert not out["recurrent_four"] and not out["lower_vocals"]
