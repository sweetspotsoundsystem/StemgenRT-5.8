from collections import Counter

import pytest
import torch

from stemgenrt import vocal_cleared_bass as model


def test_upper_vocal_filter_uses_only_current_and_previous_physical_samples():
    kernel = model.low_kernel("cpu")
    voice = torch.zeros(1, 2, 637)
    voice[:, 0, 190:] = 1.
    voice[:, 1, 389] = .125
    history = torch.zeros(1, 2, 255)
    expected, _ = model.upper_chunk(voice,history,kernel)
    blocs = []
    for part in voice.split([47, 256, 73, 261], -1):
        y, history = model.upper_chunk(part,history,kernel)
        blocs.append(y)
    torch.testing.assert_close(torch.cat(blocs,-1), expected, atol=2e-7, rtol=1e-6)
    assert not torch.count_nonzero(expected[:,0,:190])
    assert not torch.count_nonzero(expected[:,1,:389])
    assert expected[0,0,-1].abs()<3e-6


def test_only_oracle_hypothesis_can_read_clean_vocals_and_controls_share_a_bass_pass(monkeypatch):
    counts = Counter()
    def stream(child, wave, device):
        counts[child] += 1
        return (wave.square()+.3*wave)*.5
    monkeypatch.setattr(model.cascade,"stream",stream)
    peers = {s:s for s in ("drums","bass","vocals")}
    wave = torch.linspace(-.3,.55,128*41*2).reshape(1,2,-1)
    settings={"full_voice":("full_voice",0.),"upper_voice":("upper_voice",0.),"oracle_voice":("oracle_voice",1.)}
    first=model.signals(peers,wave,"cpu",settings,wave)[-1]
    assert counts["bass"]==3 and first["full_voice"] is first["upper_voice"]
    second=model.signals(peers,wave,"cpu",settings,-wave)[-1]
    assert torch.equal(first["full_voice"],second["full_voice"])
    assert not torch.equal(first["oracle_voice"],second["oracle_voice"])
    with pytest.raises(ValueError,match="reference-free"):
        model.render(peers,wave,"cpu",{},{},"oracle_voice")


def test_vocal_fraction_selection_requires_gpu():
    x=torch.zeros(len(model.SETTINGS),dtype=torch.float64)
    with pytest.raises(ValueError,match="CUDA"):
        model.select(x,x,x)
