import torch
import pytest

from stemgenrt import inward_protection as inward


def close(dry, primary):
    drums, bass, vocals = primary
    return torch.stack((drums, bass, vocals, dry - ((drums + bass) + vocals)))


def test_inward_margin_covers_nonzero_silent_and_partial_blocks():
    gen = torch.Generator().manual_seed(831)
    dry = .1 * torch.randn(2, 2191, generator=gen)
    dry[:, 1024:2048] = 0
    baseline = close(dry, .04 * torch.randn(3, 2, dry.shape[-1], generator=gen))
    raw = close(dry, baseline[:3] + .01 * torch.randn(baseline[:3].shape, generator=gen))
    result, proof = inward.protect(dry, baseline, raw)
    assert proof["blocks"] == 3 and proof["source_inequalities"] == 24 and proof["violations"] == 0
    assert torch.equal(result[3], dry - ((result[0] + result[1]) + result[2]))
    for left in range(0, dry.shape[-1], 1024):
        section = slice(left, left+1024)
        for target in (dry[:, section], torch.zeros_like(dry[:, section])):
            before = (baseline[..., section].double() - target).square().sum((-1, -2))
            after = (result[..., section].double() - target).square().sum((-1, -2))
            assert torch.all(after <= before)
    identical, _ = inward.protect(dry, baseline, baseline)
    assert torch.equal(identical, baseline)


def test_perfectly_isolated_sources_are_preserved():
    gen = torch.Generator().manual_seed(8541)
    dry = .1 * torch.randn(2, 1051, generator=gen)
    raw = close(dry, .08 * torch.randn(3, 2, 1051, generator=gen))
    for role in range(4):
        baseline = torch.zeros_like(raw)
        baseline[role] = dry
        result, _ = inward.protect(dry, baseline, raw)
        assert torch.equal(result, baseline)


@pytest.mark.parametrize("historical_outside", [0, None])
def test_native_challenge_uses_the_recorded_arms_and_counts_both_intervals(monkeypatch, historical_outside):
    from stemgenrt import inward_native_replay as replay

    dry = .1 * torch.randn(2, 3123, generator=torch.Generator().manual_seed(27))
    base = close(dry, torch.stack((.4*dry, .3*dry, .2*dry)))
    window = slice(1024, 3072)
    cropped = base[..., window]
    gpu = dict.fromkeys(("released", "raw", "legacy", "inward"), cropped)
    monkeypatch.setattr(replay.fusion, "passes", lambda wave, render, arms: (base.numpy(), {"reverse":base.numpy()}))
    monkeypatch.setattr(replay.fusion, "blend", lambda wave, released, extra, weights: released)
    monkeypatch.setattr(replay.evaluation, "evaluate", lambda *args: (gpu, {}, {}))
    h = replay.direction.tensor_hash(cropped)
    arms = ("released", "raw", "protected") if historical_outside is not None else tuple(gpu)
    comparisons, verified = replay._compare_case(dry, None, None, None, None, window,
                                                  dict.fromkeys(arms, h), historical_outside)
    assert set(comparisons) == set(gpu)
    assert all(row["outside"] == 0 and row["samples"] == 8*2048 for row in comparisons.values())
    assert verified == 2 * 8 * (4 + 2)
