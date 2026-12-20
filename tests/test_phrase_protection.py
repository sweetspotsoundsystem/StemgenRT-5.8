import math

import pytest
import torch

from stemgenrt import phrase_protection_evaluation as phrase
from stemgenrt import solo_mute_protection as safe


def closed(dry, first_three):
    drums, bass, vocals = first_three
    return torch.stack((drums, bass, vocals, dry - ((drums + bass) + vocals)))


def example(length):
    t = torch.arange(length, dtype=torch.float64) * (2 * math.pi / 1024)
    dry = torch.stack((t.sin(), (2 * t).sin())).float()
    base = torch.stack((.4 * dry, .3 * dry, .2 * dry))
    interference = .3 * torch.stack(((4 * t).cos(), (3 * t).cos())).float()
    noise = torch.stack((interference, -interference, .5 * interference))
    return dry, closed(dry, base + noise), closed(dry, base + .5 * noise)


def test_phrase_certificate_covers_two_full_intervals_and_a_partial_interval():
    dry, baseline, candidate = example(2 * phrase.COARSE + 777)
    result, proof = safe.protect(dry, baseline, candidate, block_samples=phrase.COARSE)
    assert proof == dict(blocks=3, changed_blocks=3, source_inequalities=24, violations=0)
    for start in range(0, dry.shape[-1], phrase.COARSE):
        region = slice(start, start + phrase.COARSE)
        for target in (torch.zeros_like(dry[:, region]), dry[:, region]):
            original = (baseline[..., region].double() - target).square().sum((-1, -2))
            modified = (result[..., region].double() - target).square().sum((-1, -2))
            assert torch.all(modified <= original)
    assert (result - candidate).abs().mean() < .02 * (baseline - candidate).abs().mean()
    assert torch.equal(result[3], dry - ((result[0] + result[1]) + result[2]))


def test_both_arms_score_identical_centrally_aligned_audio():
    dry, baseline, fourth = example(phrase.SIZE)
    weights = torch.full((3, 3), .25, dtype=torch.float64)
    actual, coarse, fine = phrase.compare(dry, baseline, fourth, weights)
    window = slice(phrase.START, phrase.STOP)
    assert torch.equal(actual["released"], baseline[..., window])
    assert set(actual) == {"released", "raw", "fine", "coarse"}
    for size, arm, cert in ((phrase.COARSE, "coarse", coarse), (safe.BLOCK, "fine", fine)):
        expected, proof = safe.protect(dry[:, window], baseline[..., window], actual["raw"], block_samples=size)
        assert torch.equal(actual[arm], expected)
        assert proof == cert and proof["source_inequalities"] == 8 * (phrase.STOP - phrase.START) // size
    # Equal gains in all filter bands reproduce the pointwise quarter correction.
    expected_raw = baseline[:3, :, window] + .25 * (fourth[:3, :, window] - baseline[:3, :, window])
    torch.testing.assert_close(actual["raw"][:3], expected_raw, rtol=1e-6, atol=2e-7)


def test_invalid_projection_duration():
    dry, baseline, candidate = example(37)
    with pytest.raises(ValueError, match="positive stereo block length"):
        safe.protect(dry, baseline, candidate, block_samples=0)
