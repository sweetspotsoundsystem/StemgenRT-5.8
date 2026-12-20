import copy
import math

import pytest
import torch

from stemgenrt import reflected_vocal_update as study


@pytest.mark.parametrize("uu,vv,dot,expected", [(4., 1., 2., (2., 1.)), (4., 1., -2., (0., -1.)),
                                               (4., 0., 0., (0., 0.)), (0., 0., 0., (0., 0.))])
def test_positive_projection(uu, vv, dot, expected):
    assert study.coefficients(uu, vv, dot) == expected


def test_invalid_projection_and_cpu_assembly():
    with pytest.raises(ValueError):
        study.coefficients(math.inf, 1., 0.)
    with pytest.raises(RuntimeError, match="requires CUDA"):
        study.assemble({a: {"v": torch.ones(2)} for a in study.SOURCES})


def test_primary_and_studio_guards_are_independent_of_the_descriptive_arm():
    stat = dict(mean=.04, artists={"vocal_rich": 96}, ci95=[.01, .07], ci975=[.005, .08])
    row = {k: copy.deepcopy(stat) for k in ("vocals", "other", "four_stems", *study.study.KINDS[1:])}
    row["drums"] = {"mean": 0.}
    row["bass"] = {"mean": 0.}
    panels = {k: {"reflected_vs_joint": copy.deepcopy(row)} for k in study.PANELS}
    panels["prospective"]["reflected_vs_ordinary"] = copy.deepcopy(row)
    assert all(study.criteria(panels).values())
    panels["prospective"]["reflected_vs_ordinary"]["vocals"]["ci975"][0] = 0.
    panels["transfer"]["reflected_vs_joint"]["vocals"]["mean"] = -.005
    panels["prospective"]["reflected_vs_joint"]["vocals"]["artists"] = {"vocal_rich": 71}
    panels["development"]["reflected_vs_joint"]["drums_solo"]["mean"] = -.051
    failed = {name for name, passed in study.criteria(panels).items() if not passed}
    assert failed == {"coverage", "ordinary_vocals", "studio", "guards"}
