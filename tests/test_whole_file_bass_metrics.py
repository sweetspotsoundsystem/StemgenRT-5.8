"""Verify the file decision, physical backing scores and rejection of damaged evidence."""
from copy import deepcopy

import numpy as np
import pytest
import torch

from stemgenrt import whole_file_bass_evaluation as replay
from stemgenrt import whole_file_bass_metrics as score

RATE = score.RATE


def fixture(n):
    media = {k: torch.full((2, n), v) for k, v in zip(score.ROLES, (.032, .125, .070, .011), strict=True)}
    media["mixture"] = sum(media.values())
    return media


def predict(kind, n, *, gate, accurate=False, bass_offset=0., quiet_trap=False, leak=.61):
    media = fixture(n)
    x, truth, scale = replay.physical(media, kind, "cpu")
    b = (1. + bass_offset) * x if gate else x * .25
    d, v = leak * x, .025 * x
    if kind in score.PAIRS and (accurate or quiet_trap):
        role, _, _ = score.PAIRS[kind]
        ref = truth[score.ROLES.index(role)]
        forecast = ref.clone()
        if quiet_trap:
            forecast[:, RATE:] *= 10.
        if role == "vocals":
            v = forecast
        else:
            d, v = forecast, d
    y = torch.stack((d, b, v, x - ((d + b) + v)))
    row = score.measure(kind, x, truth, y, scale, "cpu")
    return row, x, truth, y


@pytest.fixture(scope="module")
def panel():
    return {k: predict(k, RATE + 17, gate=k == "bass_solo")[0] for k in score.KINDS}


@pytest.mark.parametrize("kind", score.KINDS)
@pytest.mark.parametrize("gate", (False, True))
def test_complete_scores_match_direct_energy(kind, gate):
    row, x, truth, old = predict(kind, RATE + 3, gate=gate)
    assert row["profile"]["selected"]["strict"] is gate
    new = old.clone()
    if gate:
        new[[0, 2]] /= 4.
        new[3] = x - ((new[0] + new[1]) + new[2])
    ref = np.stack([np.zeros_like(x.numpy()) if t is None else t.numpy() for t in truth]).astype("d")
    for k, v in (("before", ref - old.numpy()), ("trial", ref - new.numpy()), ("target", ref)):
        np.testing.assert_allclose(row[k], np.square(v).sum(axis=(1, 2)), rtol=1.e-10)
    if kind in score.PAIRS:
        i = score.ROLES.index(score.PAIRS[kind][0])
        for j, region in enumerate((slice(0, RATE), slice(RATE, None))):
            data = np.stack([ref[i], ref[i] - old.numpy()[i], ref[i] - new.numpy()[i]])[..., region]
            np.testing.assert_allclose(row["seconds"][j], np.square(data).sum(axis=(1, 2)), rtol=1.e-10)


@pytest.mark.parametrize("kind", score.PAIRS)
@pytest.mark.parametrize("tail", (0, 1, RATE - 1))
def test_short_damage_even_if_total_improves(kind, tail):
    row, _, _, _ = predict(kind, 2 * RATE + tail, gate=True, quiet_trap=True)
    result = score.consequence(kind, row, "strict")
    assert row["profile"]["selected"]["strict"] is True
    assert result["gain"] > 0. and not result["file_harm"]
    assert result["active"] == 2 and result["second_harm"] == 1
    assert result["worst_second"] == 0 and result["worst_gain"] < -1.
    assert len(row["seconds"]) == (3 if tail else 2)


@pytest.mark.parametrize("role", ("drums", "vocals"))
def test_incomplete_tail_changes_whole_file_selection(role):
    kind = role + "_30_negative"
    short, long = [predict(kind, n, gate=True, quiet_trap=True, leak=.51)[0]
                   for n in (2 * RATE, 3 * RATE - 1)]
    assert short["profile"]["other"] > .1 * short["profile"]["energy"]
    assert long["profile"]["other"] < .1 * long["profile"]["energy"]
    assert score.consequence(kind, short, "strict")["second_harm"] == 1
    assert score.consequence(kind, long, "strict")["second_harm"] == 0


@pytest.mark.parametrize("kind", score.PAIRS)
def test_partial_second_never_counts(kind):
    row, _, _, _ = predict(kind, RATE - 1, gate=True, accurate=True)
    result = score.consequence(kind, row, "strict")
    assert not result["active"] and not result["second_harm"]
    assert result["worst_second"] is None and result["worst_gain"] is None
    assert result["file_harm"]


@pytest.mark.parametrize("kind", score.PAIRS)
def test_selection_follows_its_own_threshold(kind):
    row, _, _, _ = predict(kind, RATE, gate=True, bass_offset=.02, accurate=True)
    assert row["profile"]["selected"] == dict(loose=True, strict=True, very_strict=False)
    assert score.consequence(kind, row, "strict")["file_harm"]
    strictest = score.consequence(kind, row, "very_strict")
    assert strictest["gain"] == 0. and not strictest["file_harm"] and not strictest["changed"]
    assert strictest["after"] == row["before"]


@pytest.mark.parametrize("kind", score.PAIRS)
@pytest.mark.parametrize("change,fail", ((.99, False), (1.01, True)))
def test_numerical_decision_limits(kind, change, fail):
    obs = {"profile": {"selected": {"strict": True}, "frames": RATE},
           "before": [1.] * 4, "trial": [10. ** (.005 * change)] * 4,
           "before_sha256": ["a"] * 4, "trial_sha256": ["b"] * 4,
           "seconds": [[2 * RATE * 1.e-6, 1., 10. ** (.025 * change)]]}
    res = score.consequence(kind, obs, "strict")
    assert res["file_harm"] is fail and res["second_harm"] == int(fail) and res["active"] == 1
    obs["seconds"][0][0] *= .999
    quiet = score.consequence(kind, obs, "strict")
    assert not quiet["second_harm"] and not quiet["active"]


def test_success_and_missing_population(panel):
    good = score.summarize([panel] * 14, "strict")
    assert good["retain"] and good["high"] == 14 and good["remaining"] == 0
    assert good["physical_inputs"] == 294 and good["pooled_reduction_db"] > 10.
    assert good["selected"] == 14 and not good["flagged_controls"]
    with pytest.raises(ValueError):
        score.summarize([panel] * 13, "strict")
    partial = panel.copy()
    del partial["drums_solo"]
    with pytest.raises(ValueError):
        score.summarize([partial] + [panel] * 13, "strict")


@pytest.mark.parametrize("kind", [k for k in score.KINDS if k != "bass_solo"])
def test_one_bad_control_or_backing_fails_decision(panel, kind):
    row, _, _, _ = predict(kind, RATE + 17, gate=True, accurate=True)
    result = score.summarize([panel] * 13 + [panel | {kind: row}], "strict")
    assert not result["retain"]
    if kind in score.PAIRS:
        assert result["backing"][kind]["file_harm"] == 1
        assert not result["backing_safe"]
    else:
        assert result["flagged_controls"] == 1


@pytest.mark.parametrize("kind", [k for k, v in score.PAIRS.items() if v[1] == -20])
def test_mandatory_loud_control_coverage(panel, kind):
    row, _, _, _ = predict(kind, RATE + 17, gate=True)
    result = score.summarize([panel] * 13 + [panel | {kind: row}], "strict")
    assert not result["backing_safe"]
    row, _, _, _ = predict(kind, RATE - 1, gate=False)
    result = score.summarize([panel] * 13 + [panel | {kind: row}], "strict")
    assert not result["retain"] and result["backing"][kind]["missing"] == 1


@pytest.mark.parametrize("kind", ("bass_solo", "natural", "drums_30_positive", "vocals_40_negative"))
@pytest.mark.parametrize("field,value", (
    (("profile", "frames"), 1), (("profile", "energy"), -1.),
    (("profile", "other"), -1.), (("profile", "bass_error"), -1.),
    (("profile", "low_fraction"), 1.1), (("profile", "low"), -2.),
    (("profile", "centers"), -1), (("profile", "total"), float("nan")),
    (("profile", "selected", "strict"), 0), (("exact_residual",), False),
    (("mixture_sha256",), "abc"), (("before", 1), -2.), (("trial", 1), 42.),
    (("before_sha256", 1), "A" * 64), (("trial_sha256", 1), "e" * 64),
    (("target", 2), float("inf")), (("target",), [1., 2.]), (("scale",), 0.),
    (("seconds",), [[-1., -1., -1.]])))
def test_reject_damaged_rows(panel, kind, field, value):
    row = deepcopy(panel[kind])
    item = row
    for key in field[:-1]:
        item = item[key]
    item[field[-1]] = value
    with pytest.raises(ValueError):
        score.validate(kind, row)


@pytest.mark.parametrize("kind", score.PAIRS)
def test_timing_and_sign(panel, kind):
    row = deepcopy(panel[kind])
    row["scale"] *= -1.
    with pytest.raises(ValueError):
        score.validate(kind, row)
    row["scale"] *= -1.
    row["seconds"][0][2] += 1.
    with pytest.raises(ValueError):
        score.validate(kind, row)


def test_cuda_only_and_distinct_repeats(tmp_path):
    assert len(set(score.REPEAT)) == 3 and set(score.REPEAT) <= set(score.KINDS)
    with pytest.raises(RuntimeError):
        replay.require_cuda({"stop_files": [], "gpu_uuid": "no-gpu"})
    with pytest.raises(RuntimeError):
        replay.require_cuda({"identity_check_only": True})
    stop = tmp_path / "stop"
    stop.touch()
    with pytest.raises(SystemExit):
        replay.require_cuda({"stop_files": [str(stop)]})
