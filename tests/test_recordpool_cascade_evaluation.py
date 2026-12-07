from copy import deepcopy

from stemgenrt.recordpool_cascade_evaluation import decision, summarize


def test_artist_weights_and_absent_strata():
    groups = {"instrumental":[1.0], "vocal_rich":[3.0]*3}
    result = summarize(groups, 3)
    assert result["mean"] == 2.5 and result["ci95"] == result["ci975"] == [2.5, 2.5]
    assert result["artists"] == {"instrumental":1, "vocal_rich":3}
    vocals = summarize({"instrumental":[], "vocal_rich":[2.0]*2}, 3)
    assert vocals["mean"] == 2.0 and vocals["by_stratum"]["instrumental"] is None
    assert vocals["ci975"] == [2.0, 2.0]
    assert summarize({"instrumental":[], "vocal_rich":[]}, 3)["ci95"] == [None, None]


def test_decisions_use_registered_interval_guards_and_both_strata():
    tab = {k:summarize({"instrumental":[.125], "vocal_rich":[.125]}, 4)
           for k in ("bass","other","instruments","solo","absent")}
    assert all(decision(tab, protected=False).values()) and all(decision(tab, protected=True).values())
    tab["bass"]["ci975"][0] = -.001
    assert decision(tab, protected=False)["bass"] and not decision(tab, protected=True)["bass"]
    missing = deepcopy(tab)
    missing["bass"]["by_stratum"]["instrumental"] = None
    assert not decision(missing, protected=False)["both_strata"]
    tab["solo"]["mean"] = -.06
    assert decision(tab, protected=False)["isolated"] and not decision(tab, protected=True)["isolated"]
