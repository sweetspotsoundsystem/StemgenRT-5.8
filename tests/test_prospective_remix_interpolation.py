from copy import deepcopy

import pytest
import torch

from stemgenrt import prospective_commercial_artists as artists, prospective_remix_interpolation as midpoint
from stemgenrt.stereo_wiener_training import KINDS


def test_reference_level_uses_aligned_channels_and_strata_keep_blind_order():
    v=torch.tensor([[1.,-1.],[-1.,1.]])
    assert artists.reference_vocal_fraction(v,3*v)==.2
    assert artists.reference_vocal_fraction(v*0,v*0)==0.
    rows=[dict(id=k,reference_vocal_fraction=e) for k,e in (("d",.5),("c",.7),("b",.5),("a",.1))]
    result=artists.level_strata(rows)
    assert [v["id"] for v in result]==["d","c","b","a"]
    assert [v["root"] for v in result]==["higher_vocal_level","higher_vocal_level","lower_vocal_level","lower_vocal_level"]
    with pytest.raises(ValueError):artists.level_strata(rows+[rows[0]])


def test_midpoint_is_constructed_only_on_cuda():
    with pytest.raises(RuntimeError,match="CUDA"):midpoint.combine({},{},"cpu")


def test_lower_level_vocal_guard_and_preference_are_separate_measured_questions():
    groups={"lower_vocal_level":64,"higher_vocal_level":64}
    row={k:dict(mean=.04,ci95=[.01,.08],artists=groups) for k in ("vocals","other","four_stems",*KINDS[1:])}
    row.update({k:{"mean":0.} for k in ("drums","bass")})
    table={k:deepcopy(row) for k in ("halfway_vs_original","full_vs_original","halfway_vs_full")}
    strata={k:{r:deepcopy(row) for r in groups} for k in table}
    checks,prefer=midpoint.decisions(table,strata,{"artists":128})
    assert prefer and all(all(v.values()) for v in checks.values())
    strata["halfway_vs_full"]["lower_vocal_level"]["vocals"]["mean"]=.001
    checks,prefer=midpoint.decisions(table,strata,{"artists":128})
    assert all(checks["halfway"].values()) and not prefer
    strata["full_vs_original"]["lower_vocal_level"]["vocals"]["ci95"][0]=-.03
    assert not midpoint.decisions(table,strata,{"artists":128})[0]["full"]["lower_vocals"]
