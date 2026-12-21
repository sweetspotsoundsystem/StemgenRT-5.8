"""Regression checks for replaying all earlier control families."""
import copy
import math

import pytest
import torch

from stemgenrt import stem_balance_evaluation as control
from stemgenrt import stem_extension_evaluation as trial


def test_identical_protocol_with_one_more_method():
    assert trial.METHODS == (*control.METHODS, "extension")
    assert trial.METHODS[-4:] == ("separate", "assignment", "balance", "extension")
    assert trial.PROGRAM["measurements"] == trial.PROGRAM["matched_balance_replays"] == 1362
    assert trial.PROGRAM["bootstrap"] == 20000
    assert trial.PROGRAM["response_pairs"] == 256
    assert "matched_assignment_replays" not in trial.PROGRAM
    with pytest.raises(ValueError):
        trial.outcomes({}, {})


def example(name, ratios=None):
    roles = trial.metrics.ROLES
    targets = [1.] * 4
    for i, role in enumerate(roles):
        if name == role + "_solo":
            targets = [float(i == t) for t in range(4)]
        elif name == role + "_absent":
            targets[i] = 0.
    ratios = ratios or {}
    errors = {k:[ratios.get(k, 1.)]*4 for k in trial.METHODS}
    return dict(whole=dict(target=targets, mix=4., error=errors), conservation=0.)


def fixtures(panel, gain):
    def samples(views):
        return [dict(root=r, cuts=[{v:example(v, {"separate":.95, "assignment":.925, "balance":.9, "extension":gain})
                                    for v in views} for _ in range(2)])
                for r in trial.base.data.ROOTS[panel] for _ in range(4)]
    return samples(trial.SINGLE), samples(trial.base.data.masks.MODES)


@pytest.mark.parametrize("panel", trial.base.data.PANELS)
@pytest.mark.parametrize("ratio", [.009, .01, .012, .40, .899, 1., 1.3])
def test_real_control_is_balance(panel, ratio):
    rows, pairs = fixtures(panel, ratio)
    card = trial.screen_card(panel, rows, pairs)
    assert card["matched"] == (ratio <= .4)
    assert card["hundredfold"] == (ratio <= .01)
    assert "balance" in card["dense"]["effects"]
    assert "separate" not in card["dense"]["effects"]
    assert card["dense"]["effects"]["balance"]["db"] == pytest.approx(10.*math.log10(.9/ratio))
    assert card["ordinary"]["extension"]["separate"]["mean"] == pytest.approx(10.*math.log10(.95/ratio), abs=2e-5)


@pytest.mark.parametrize("field", ["blend", "assignment", "matched", "controls", "transitions", "exchange", "workers",
                                   "response", "stems", "dense"])
def test_preserve_each_required_check(field):
    rows, pairs = fixtures("studio", .5)
    for r in pairs if field == "transitions" else rows:
        for i, cut in enumerate(r["cuts"]):
            if field == "transitions":
                cut["fade"]["whole"]["error"]["extension"] = [2.]*4
                continue
            x = cut["natural"]["whole"]
            if field == "dense":
                x["target"][i] = 0.
            elif field == "controls":
                cut["vocals_solo"]["whole"]["error"]["extension"][2] = 3.
            elif field == "stems":
                x["error"]["extension"][0] = 1.3
            else:
                name = {"blend":"separate", "matched":"balance"}.get(field, field)
                x["error"][name] = [.30]*4
    result = trial.screen_card("studio", rows, pairs)
    assert not result["matched"] and not result["gates"][field]


def test_tied_dense_panel_cannot_qualify():
    rows, _ = fixtures("studio", .75)
    for r in rows:
        r["cuts"][0]["natural"]["whole"]["error"]["extension"] = [.95]*4
    result = trial.dense_music(rows)
    assert result["effects"]["balance"]["db"] > .05
    assert result["effects"]["balance"]["wins"] * 2 == result["passages"]
    assert not result["passes"]


@pytest.mark.parametrize("duplicate", ["start", "extension", "missing"])
def test_reject_missing_baseline(duplicate):
    rows, _ = fixtures("studio", .5)
    with pytest.raises(ValueError):
        trial.dense_music(rows, rule=trial.train.RULE | dict(control=duplicate))


@pytest.mark.parametrize("method", control.METHODS)
@pytest.mark.parametrize("key", ["outputs", "first", "whole", "removals"])
def test_all_earlier_controls_must_match(method, key):
    powers = dict(target=[1.]*4, mix=2., error={k:[.5]*4 for k in trial.METHODS})
    identity = dict(input="sample", aligned=True, conservation=0.,
                    outputs={k:"fixed" for k in trial.METHODS},
                    first=copy.deepcopy(powers), whole=copy.deepcopy(powers),
                    removals={k:dict(energy=1., mix=2., methods={t:[.6] for t in trial.METHODS})
                              for k in trial.metrics.ROLES})
    result = copy.deepcopy(identity)
    result["outputs"]["extension"] = "candidate"
    trial.matched_record(result, identity)
    if key == "outputs":
        result[key][method] = "other"
    elif key == "removals":
        result[key]["vocals"]["methods"][method][0] = 1.
    else:
        result[key]["error"][method][0] = 2.
    with pytest.raises(ArithmeticError):
        trial.matched_record(result, identity)


@pytest.mark.parametrize("f", ["score_batch", "score", "variants"])
def test_gpu_required_before_reading_models(tmp_path, f, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda:False)
    with pytest.raises(RuntimeError):
        getattr(trial, f)(dict(stop_files=[], gpu_uuid="denied"), "-", tmp_path, {})
    assert not list(tmp_path.iterdir())
