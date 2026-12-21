import torch

from stemgenrt import frequency_resolved_vocal_consensus as bands
from stemgenrt import vocal_consensus_oracle as scalar


def test_nonoverlapping_tones_can_move_in_opposite_directions_from_the_scalar_target():
    n = scalar.WINDOW
    t = torch.arange(n, dtype=torch.float64) * (2.*torch.pi/n)
    low = torch.cos(7*t).expand(2,-1)
    high = torch.sin(450*t).expand(2,-1)
    anchor = torch.zeros_like(low)
    delta = low + high
    truth = .9*low + .1*high
    implied = .8*low + .2*high
    actual, stats = bands.frequency_target(anchor, delta, truth, implied)
    expected = .8*low + .2*high
    torch.testing.assert_close(actual,expected,atol=1e-12,rtol=1e-12)
    assert stats["adapted"].tolist() == [True]
    assert torch.all(stats["vocals_band"] < stats["vocals_scalar"])
    assert torch.all(stats["other_band"] < stats["other_scalar"])
    torch.testing.assert_close(stats["band_energy"].sum(-1), stats["squared_step"])


def test_dc_nyquist_and_silent_windows_preserve_two_physical_error_identities():
    n = scalar.WINDOW
    nyquist = torch.ones(n,dtype=torch.float64)
    nyquist[1::2] = -1.
    a = torch.zeros(2,2*n,dtype=torch.float64)
    delta = a.clone()
    delta[:,:n] = 1.+nyquist
    truth, other = a.clone(), a.clone()
    truth[:,:n] = 1.
    other[:,:n] = .75
    wave, stats = bands.frequency_target(a,delta,truth,other)
    torch.testing.assert_close(wave[:,:n], torch.full_like(wave[:,:n],.75),atol=1e-13,rtol=0)
    assert not wave[:,n:].any() and not stats["adapted"][1]
    torch.testing.assert_close(stats["band_energy"].sum(-1),delta.unflatten(-1,(-1,n)).square().sum((0,2)))
    assert stats["band_fraction"].isfinite().all()


def test_disagreeing_references_retain_the_scalar_in_audible_bands():
    rng = torch.Generator().manual_seed(928)
    anchor = torch.randn((2,8192),generator=rng,dtype=torch.float64)
    change = torch.randn(anchor.shape,generator=rng,dtype=torch.float64)
    truth, implied = anchor-.3*change, anchor+1.3*change
    target, stats = bands.frequency_target(anchor,anchor+change,truth,implied)
    torch.testing.assert_close(target,anchor,atol=0,rtol=0)
    assert not stats["adapted"].any()
