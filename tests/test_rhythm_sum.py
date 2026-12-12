"""Fixed-input arithmetic, layout, provenance and physical source tests."""
import math

import numpy as np
import pytest
import torch

from stemgenrt import rhythm_measurements as score, rhythm_sum as model


def test_lowpass_partial_hop_and_reset():
    x = torch.randn((3, 2, 44107), generator=torch.Generator().manual_seed(137))
    y = model.lowpass(x)
    p = math.exp(-2 * math.pi * 250 / 44100)
    original = x.double().numpy()
    expected = np.zeros_like(original)
    for i in range(x.size(-1)):
        expected[..., i] = p * expected[..., i-1] + (1.-p) * original[..., i]
    np.testing.assert_allclose(y.numpy(), expected, atol=1e-7, rtol=1e-7)
    assert torch.equal(y[..., :1233], model.lowpass(x[..., :1233]))
    assert torch.count_nonzero(model.lowpass(x[..., :1] * 0)) == 0


def test_joint_rules_partial_tail_and_vocal_bypass():
    rng = torch.Generator().manual_seed(1212)
    mix = torch.randn(2, 2, 533, generator=rng)
    stems = torch.randn(2, 4, 2, 533, generator=rng)
    joint = torch.randn(2, 4, 2, 533, generator=rng)
    stems[0, :, :, :128] = 0
    out = dict(model.predictions(mix, stems, joint))
    assert tuple(out) == model.CONTROLS
    for name, y in out.items():
        assert torch.isfinite(y).all()
        d, b, v, o = y.unbind(1)
        assert torch.equal(o, mix - ((d + b) + v))
        if name != "full":
            assert torch.equal(v, stems[:, 2])
    for s in ("sum", "smooth", "level", "shape"):
        assert not torch.count_nonzero(out[s][0, :2, :, :128])
    changed = joint.clone()
    changed[:, 2:] += 3
    altered = dict(model.predictions(mix, stems, changed))
    assert torch.equal(out["sum"], altered["sum"])
    shifted = joint.clone()
    shifted[..., 384:] *= -1
    newer = dict(model.predictions(mix, stems, shifted))
    assert torch.equal(out["sum"][..., :384], newer["sum"][..., :384])
    with pytest.raises(ValueError):
        list(model.predictions(mix, stems, joint[..., :-1]))


def test_interventions_and_boundaries():
    values = {k: torch.full((2, score.LENGTH), float(j+1)) for j, k in enumerate(score.ROLES)}
    values["mixture"] = sum(values.values())
    for kind in score.KINDS:
        x, truth = score.intervention(values, kind)
        assert torch.equal(truth.sum(0), x)
        if kind.endswith("_absent"):
            assert not torch.count_nonzero(truth[score.ROLES.index(kind.split("_")[0])])
    frames = torch.zeros((1, 4, 2, score.LENGTH))
    frames[..., score.START+128:] = 1
    res = score.details(frames, torch.full((1, 4, 5), 1e4))
    assert res.shape == (1, 19)
    assert (res[:, 8:12] == 2).all() and (res[:, 12:16] == 0).all()


def test_score_separates_activity_and_silence():
    assert score.stats([1., 1., 3.], ["a", "a", "b"])["mean"] == 2.
    assert score.stats([None, 1.], ["a", "b"])["mean"] is None
    item = dict(mix_energy=100., target_energy=[20., 0., 20., 30.],
                errors=dict(parent=[1.]*4, candidate=[.5]*4), active=[5, 0, 5, 5],
                details=dict(parent=[1.]*19, candidate=[2.]*19))
    case = dict(views={"natural": item, "bass_absent": item})
    result = score.gains(case, "candidate", "parent")
    assert result["bass"] is None and result["four_stems"] is None
    assert result["bass_absent"] == pytest.approx(3.0103, abs=1e-4)
    assert result["active_average"] is None


def test_summed_errors_are_pooled_before_conversion_and_recovery_rejects_wrong_identity(tmp_path):
    from stemgenrt import frozen_rhythm_evaluation as study
    from stemgenrt.peer_readout_training import save

    item = dict(mix_energy=100., target_energy=[20., 10., 20., 30.],
                errors=dict(parent=[1.]*4, candidate=[.5]*4), active=[5, 5, 5, 5],
                details=dict(parent=[1.]*19, candidate=[2.]*19), total_windows=5,
                exact_residual=True, vocal_bypass=True)
    cuts = [{k: item for k in score.KINDS} for _ in range(2)]
    cuts[1]["natural"] = item | dict(errors=dict(parent=[3.]*4, candidate=[.5]*4))
    path = tmp_path / "clip.json"
    save(path, dict(identity="expected", cuts=cuts))
    with pytest.raises(ValueError):
        study.recover(path, dict(identity="other"))
    recovered = study.pool(study.recover(path, dict(identity="expected")))
    assert recovered["natural"]["total_windows"] == 10
    values = score.gains(dict(views=recovered), "candidate", "parent")
    assert values["four_stems"] == pytest.approx(6.0206, abs=1e-4)
    assert values["drums_absent"] == pytest.approx(3.0103, abs=1e-4)


def test_ordinary_screen_requires_stem_and_interval_protection():
    row = dict(four_stems=dict(mean=.05, n=16, lower=.01), drums=dict(mean=.1),
               bass=dict(mean=.08), vocals=dict(mean=0.), other=dict(mean=.02))
    assert score.screen(row)
    assert not score.screen(row | dict(four_stems=dict(mean=.05, n=16, lower=0.)))
    assert not score.screen(row | dict(drums=dict(mean=-1e-8)))
    assert not score.screen(row | dict(vocals=dict(mean=.001)))
    assert not score.screen(row | dict(four_stems=dict(mean=.1, n=15, lower=.04)))
