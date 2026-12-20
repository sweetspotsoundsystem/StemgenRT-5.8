import torch

from stemgenrt import solo_evidence, solo_routing_catalogues as study


def test_equal_catalogue_and_natural_artist_weights():
    groups={"a":[2.],"b":[0.]*3}
    assert study.interval(groups,19,True)["mean"]==1.
    assert study.interval(groups,19,False)["mean"]==.5
    assert study.interval({"a":[],"b":[2.]},19,True)["mean"] is None
    assert study.interval({"a":[],"b":[2.]},19,False)["mean"]==2.


def test_select_only_eligible_detectors_and_require_correction_on_motivating_set():
    features=torch.zeros(1,2,15,dtype=torch.float64)
    assert solo_evidence.routing(features,{},arms=())==({},{})
    scores=study.interval({"a":[.12],"b":[.12]},21,True)
    tab={k:dict(scores) for k in ("bass","other","instruments","solo","absent")}
    relative={k:dict(scores) for k in tab};relative["solo"]["mean"]=.05;relative["bass"]["mean"]=-.02
    assert not study.decision(tab,relative,"curated")["recover_solo"]
    assert not study.decision(tab,relative,"curated")["retain_bass"]
    assert all(study.decision(tab,relative,"additional").values())
