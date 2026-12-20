import pytest
import torch

from stemgenrt import bounded_residual_vocals as bounds
from stemgenrt import stereo_vocal_correction_gain as stereo
from stemgenrt import stereo_vocal_gain_training as training
from stemgenrt import vocal_correction_shrinkage as shrink


def passages():
    rng = torch.Generator().manual_seed(103)
    mix, voice, extra = [torch.randn(2, 2, 259, generator=rng) for _ in range(3)]
    full = bounds.project(mix, voice, extra, "nearest_waveform", .7)
    frac, _ = shrink.activity(mix, voice, torch.zeros((2, 2, 15), dtype=torch.float64))
    return mix, voice, full, frac


def test_all_gain_pairs_preserve_both_physical_bounds_and_reproduce_fixed_caller():
    m, v, full, f = passages()
    pairs = stereo.grid()
    assert len(set(pairs)) == 81 and pairs[0] == (.75, .75)
    waves = stereo.output(m, v, full, f, pairs)
    for w in waves:
        assert torch.all(bounds.bound_ratios(m, v, w) <= bounds.FACTOR * (1+1e-14))
    ref = shrink.estimate(m, v, full, f, torch.full((1, 3), .75, dtype=torch.float64))
    assert torch.equal(waves[:1], ref)
    assert torch.equal(waves[pairs.index((0., 0.))], v)
    assert torch.equal(waves[pairs.index((1., 1.))], full)


def test_mid_side_selection_and_channel_interchange():
    m, v, full, f = passages()
    pairs = [(.625, 1.25), (1.125, 1.125)]
    w = stereo.output(m, v, full, f, pairs)
    mirrored = stereo.output(m.flip([1]), v.flip([1]), full.flip([1]), f, pairs)
    torch.testing.assert_close(w.flip([2]), mirrored, rtol=2e-6, atol=5e-7)
    # These small perturbations lie strictly inside both vocal bounds.
    m = torch.tensor([1., -1.]).repeat(64).view(1, 1, 128).expand(1, 2, 128)
    v = .5*m
    for direction, expected in ((torch.ones(1, 2, 1), .625), (torch.tensor([[[1.], [-1.]]]), 1.25)):
        y = v + (2.**-12)*direction
        actual = stereo.output(m, v, y, f[:1, :1], [pairs[0]])[0]
        torch.testing.assert_close(actual, (v.double()+expected*(y.double()-v.double())).float(), rtol=0., atol=0.)


def test_gain_calibration_requires_cuda_and_rejects_unregistered_coefficients():
    with pytest.raises(ValueError, match="CUDA"):
        training.select([], "mid_side", "cpu")
    with pytest.raises(ValueError, match="gain pairs"):
        stereo.output(*passages(), [(1.01, .75)])
