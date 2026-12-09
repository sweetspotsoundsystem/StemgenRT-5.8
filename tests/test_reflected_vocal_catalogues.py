from copy import deepcopy

import pytest

from stemgenrt import reflected_vocal_catalogues as catalog


def test_both_new_commercial_intervals_are_required_and_external_is_descriptive_for_count():
    stat = {"mean": .03, "ci95": [.001, .06]}
    rows = {k: deepcopy(stat) for k in ("vocals", "other", "four_stems", *catalog.study.KINDS[1:])}
    rows["drums"] = rows["bass"] = {"mean": 0.}
    panels = {label: {key: deepcopy(rows) for key in ("reflected_vs_joint","reflected_vs_parallel")} for label in catalog.PANELS}
    checks, count = catalog.criteria(panels, "reflected")
    assert count == 2 and all(all(item.values()) for item in checks.values())
    panels["curated"]["reflected_vs_joint"]["four_stems"]["ci95"][0] = 0.
    panels["external"]["reflected_vs_joint"]["vocals"]["mean"] = -.006
    checks, count = catalog.criteria(panels, "reflected")
    assert count == 1 and not checks["external"]["vocals"]
    with pytest.raises(ValueError):
        catalog.criteria(panels, "orthogonal")
