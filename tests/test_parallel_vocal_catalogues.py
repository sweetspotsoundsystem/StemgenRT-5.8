from stemgenrt.parallel_vocal_catalogues import criteria
from stemgenrt.stereo_wiener_training import KINDS


def test_catalogue_requires_quality_against_both_matched_controls():
    ordinary = {k: dict(mean=.04, ci95=[.01, .07]) for k in ("other", "vocals", "four_stems", *KINDS[1:])}
    ordinary.update({k: dict(mean=0., ci95=[0., 0.]) for k in ("drums", "bass")})
    matched = {k: dict(mean=0., ci95=[-.01,.02]) for k in ("other", "vocals")}
    assert all(criteria(ordinary, matched).values())
    matched["other"]["ci95"][0] = -.026
    assert not criteria(ordinary, matched)["matched_other"]
    ordinary["vocals"]["ci95"][0] = -.026
    assert not criteria(ordinary, matched)["vocals"]
    matched["vocals"]["mean"] = None
    assert not criteria(ordinary, matched)["matched_vocal"]
