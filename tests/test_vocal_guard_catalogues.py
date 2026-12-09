from copy import deepcopy

import pytest

from stemgenrt import balanced_target_catalogues, cross_backing_catalogues, vocal_guard_catalogues
from stemgenrt.stereo_wiener_training import KINDS


@pytest.mark.parametrize(("study", "arm"), [(vocal_guard_catalogues, "dual_vocal_guard"),
                                           (balanced_target_catalogues, "balanced_target"),
                                           (cross_backing_catalogues,"cross_domain")])
def test_confirmation_requires_a_vocal_gain_over_ordinary_training_and_the_curated_floor(study, arm):
    metrics = {name: {"mean": .035, "ci95": [.01, .06]}
               for name in (*KINDS[1:], "vocals", "other", "four_stems")}
    metrics["drums"] = metrics["bass"] = {"mean": 0.}
    panels = {key: {arm + "_vs_" + b: deepcopy(metrics)
                    for b in ("trained_remix", study.fitted.RECIPE.arms[0], "parallel")} for key in study.PANELS}
    criteria, count = study.criteria(panels, arm)
    assert count == 3 and all(all(row.values()) for row in criteria.values())
    panels["curated"][arm + "_vs_parallel"]["vocals"]["mean"] = -.0051
    panels["prospective"][arm + "_vs_" + study.fitted.RECIPE.arms[0]]["vocals"]["ci95"][0] = 0.
    panels["additional"][arm + "_vs_trained_remix"]["four_stems"]["ci95"][0] = -.001
    criteria, count = study.criteria(panels, arm)
    assert count == 2 and not criteria["curated"]["original_vocals"]
    assert not criteria["prospective"]["ordinary_vocals"] and all(criteria["external"].values())
