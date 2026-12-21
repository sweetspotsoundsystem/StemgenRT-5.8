from copy import deepcopy

from stemgenrt import layer_remix_catalogues as study
from stemgenrt.stereo_wiener_training import KINDS


def test_layer_choice_requires_independent_vocals_and_the_original_curated_floor():
    arm = "mask_only"
    metric = {"mean": .03, "ci95": [.01, .05], "ci975": [.005, .055],
              "by_stratum": {"lower_vocal_level": .02}, "artists": {"lower_vocal_level": 60, "higher_vocal_level": 60}}
    row = {k: deepcopy(metric) for k in ("vocals","other","four_stems",*KINDS[1:])}
    row["drums"] = row["bass"] = {"mean": 0.}
    tables = {p: {arm+"_vs_trained_remix": deepcopy(row), arm+"_vs_parallel": deepcopy(row)} for p in study.PANELS}
    checks, count = study.criteria(tables, arm)
    assert count == 4 and all(all(v.values()) for v in checks.values())
    tables["reference_level"][arm+"_vs_trained_remix"]["vocals"]["by_stratum"]["lower_vocal_level"] = -.0001
    tables["curated"][arm+"_vs_parallel"]["vocals"]["mean"] = -.0051
    tables["external"][arm+"_vs_trained_remix"]["vocals"]["ci95"][0] = 0.
    checks, count = study.criteria(tables, arm)
    assert count == 3 and not checks["curated"]["original_vocals"] and not checks["reference_level"]["lower_half"]
