import pytest
import torch

from stemgenrt import drum_conditioned_bass as cascade
from stemgenrt import partial_drum_input as model


def test_partial_input_uses_recorded_samples_and_bypasses_silent_or_pure_drums():
    wave=torch.randn(2,2,4431)*.05
    gate=cascade.activity(wave,wave,"cpu")
    torch.testing.assert_close(model.reduced_input(wave,wave,gate,1.),wave,atol=0,rtol=0)
    drums=wave*.38;gate=cascade.activity(wave,drums,"cpu")
    torch.testing.assert_close(model.reduced_input(wave,drums,gate,.5)[...,2048:],wave[...,2048:]-.5*drums[...,2048:])
    torch.testing.assert_close(model.reduced_input(wave,drums,gate,0),wave,atol=0,rtol=0)
    with pytest.raises(ValueError):model.select(torch.tensor([1.,2.,3.,4.,5.],dtype=torch.float64))


def test_partial_input_streams_each_specialist_once_and_closes_mixture(monkeypatch):
    m=torch.randn(1,2,8791)*.05;calls=[];peers={k:k for k in ("drums","bass","vocals")}
    def render(stem,wave,device):
        calls.append(stem)
        return wave*{"drums":.3,"bass":.25,"vocals":.2}[stem]
    monkeypatch.setattr(cascade,"stream",render)
    wav=model.render(peers,m,"cpu",.5)
    assert calls==["drums","bass","vocals"]
    torch.testing.assert_close(wav[:,3],m-((wav[:,0]+wav[:,1])+wav[:,2]),atol=0,rtol=0)
    assert wav.shape==(1,4,2,8791)
