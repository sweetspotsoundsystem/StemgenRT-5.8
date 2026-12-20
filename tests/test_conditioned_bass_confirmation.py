import pytest

from stemgenrt import conditioned_bass_confirmation as experiment


@pytest.mark.parametrize(("two","sup","dist","benefit","expected"),[
    (True,True,True,False,["second_pass","supervised"]),
    (True,True,True,True,["second_pass","distilled"]),
    (False,False,True,False,["distilled"]),(False,False,False,False,[])])
def test_preselected_candidates(two,sup,dist,benefit,expected):
    assert experiment.select_candidates({"qualifies":two},{"qualified_arms":{"supervised":sup,"distilled":dist},"teacher_benefit":benefit})==expected


def test_corpus_weights_are_equal_and_interval_uses_paired_artist_values():
    result=experiment.summarize({"first":[1.0]*12,"second":[3.0]*41},314)
    assert result==dict(mean=2.,ci975=[2.,2.],by_corpus={"first":1.,"second":3.},artists={"first":12,"second":41})
    table={k:result for k in ("bass","other","four_stems","solo","absent")}
    assert all(experiment.decision(table).values())
    table["bass"]=experiment.summarize({"first":[-1.],"second":[3.]},314)
    assert not experiment.decision(table)["both_corpora"]
    table["bass"]=experiment.summarize({"first":[],"second":[3.]},314)
    assert not experiment.decision(table)["full_bass"]
