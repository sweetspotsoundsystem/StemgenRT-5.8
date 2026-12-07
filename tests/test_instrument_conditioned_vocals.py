import pytest
import torch
from stemgenrt import instrument_conditioned_vocals as model, instrument_vocal_training as train


def test_estimated_instruments_and_guard_references():
    parts={s:torch.full((2,177),float(i+1)) for i,s in enumerate(("drums","bass","vocals","other"))}
    parts["mixture"]=sum(parts.values())
    for arm,expected in zip(model.ARMS,(parts["bass"]+parts["vocals"]+parts["other"],parts["vocals"]+parts["other"]),strict=True):
        torch.testing.assert_close(model.conditioning(parts["mixture"],parts["drums"],parts["bass"],arm),expected)
    mixes,truth=train.views(parts,True)
    torch.testing.assert_close(mixes,sum(truth.values()))
    torch.testing.assert_close(mixes[1],parts["vocals"]);torch.testing.assert_close(mixes[3],parts["bass"])
    assert not truth["vocals"][2].count_nonzero() and not truth["bass"][4].count_nonzero()
    with pytest.raises(ValueError):model.conditioning(mixes,parts["drums"],parts["bass"],"remove_drums")


def test_vocal_gate_requires_preserved_bass_and_isolation():
    t={k:{"mean":.12,"ci975":[.02,.2]} for k in ("vocals","bass","other","four_stems","vocal_solo","vocal_absent","bass_solo")}
    t["bass"]["mean"]=0
    assert all(train.decide(t,.03).values())
    t["bass_solo"]["mean"]=-.101
    assert not train.decide(t,.03)["voice_on_bass"]
