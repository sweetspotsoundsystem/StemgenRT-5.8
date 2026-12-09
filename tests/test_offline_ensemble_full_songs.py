from stemgenrt import offline_ensemble_full_songs as evaluation


def test_catalogue_decision_uses_four_source_means_and_all_supported_guards():
    def row(v):
        return {"mean":v,"ci95":[.001,.3],"artists":{"studio_a":12,"studio_b":11}}
    metrics={k:row(.051) for k in (*evaluation.ROLES,"four_stems",*evaluation.scoring.KINDS[1:])}
    assert all(evaluation.qualifications("commercial",metrics).values())
    metrics["four_stems"]=row(.040)
    assert not evaluation.qualifications("studio",metrics)["four_stems"]
    assert evaluation.qualifications("external",metrics)["four_stems"]
    metrics["bass_absent"]=row(-.051)
    assert not evaluation.qualifications("external",metrics)["interventions"]
    metrics["bass_absent"]=row(None)
    assert evaluation.qualifications("external",metrics)["interventions"]
