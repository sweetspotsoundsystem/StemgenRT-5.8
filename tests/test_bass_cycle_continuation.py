import math
import torch

from stemgenrt import bass_cycle_continuation as cycle


def waves(length):
    t=torch.arange(length)/44100
    harmonic=.12*torch.sin(2*math.pi*(44100/320)*t)
    bass=torch.stack((harmonic,-harmonic))[None]
    drum=torch.zeros_like(bass)
    at=6400
    if length>at:
        j=torch.arange(length-at)/44100
        drum[...,at:]=.6*torch.exp(-20*j)*torch.sin(2*math.pi*61*j)
    return bass,drum


def test_period_continuation_preserves_stereo_phase_and_ignores_future_audio():
    bass,drums=waves(12288)
    result=cycle.correct(bass,drums)
    assert result.gain.max()>.1
    assert int((result.lag_samples[0,40:]-320).abs().max())<=16
    assert result.correlation[0,40:].min()>.96
    assert torch.equal(result.bass[:,0],-result.bass[:,1])
    changed=drums.clone();changed[...,8192:]=2.
    torch.testing.assert_close(cycle.correct(bass,changed).bass[...,:8192],result.bass[...,:8192],rtol=0,atol=2e-7)


def test_chunking_and_drum_absence():
    bass,drums=waves(12288)
    baseline=cycle.correct(bass,drums)
    state=None;rendered=[]
    for start,stop in ((0,3456),(3456,7296),(7296,12288)):
        block=cycle.correct(bass[...,start:stop],drums[...,start:stop],state)
        state=block.state;rendered.append(block.bass)
    torch.testing.assert_close(torch.cat(rendered,-1),baseline.bass,rtol=1e-5,atol=1e-6)
    empty=cycle.correct(bass,torch.zeros_like(drums))
    assert torch.equal(empty.bass,bass) and not torch.count_nonzero(empty.gain)
