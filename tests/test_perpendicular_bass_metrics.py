"""Exercise evaluation and decision boundaries using small fixed records."""
import math

import numpy as np
import pytest
import torch

from stemgenrt import perpendicular_bass_metrics as m
from stemgenrt import perpendicular_bass_evaluation as run


@pytest.mark.parametrize("name,value", [("quarter", .25), ("full", 1.)])
def test_exact_constant_summary_at_107_blocks(name, value):
    assert m.BLOCKS == 107
    x = torch.full((1, m.BLOCKS), value, dtype=torch.float32)
    before = x.clone()
    reported = run.mean_strength(name, x)
    assert reported == value and torch.equal(x, before)
    row = example()
    row["blocks"][name]["mean"] = reported
    m.validate("natural", row)
    rounded = (value * m.BLOCKS) * (1. / m.BLOCKS)
    assert rounded == math.nextafter(value, 0.)
    row["blocks"][name]["mean"] = rounded
    with pytest.raises(ValueError, match="transfer counts"):
        m.validate("natural", row)
    x[0, -1] = torch.nextafter(x[0, -1], x.new_zeros(()))
    with pytest.raises(ArithmeticError, match="fixed block"):
        run.mean_strength(name, x)


def test_fixed_coefficients_cannot_hide_behind_a_correct_average():
    x = torch.full((1, m.BLOCKS), .25, dtype=torch.float32)
    x[0, 5], x[0, 7] = 0., .5
    assert float(x.double().sum()) / m.BLOCKS == .25
    with pytest.raises(ArithmeticError, match="fixed block"):
        run.mean_strength("quarter", x)


@pytest.mark.parametrize("name", ["level", "acoustic"])
def test_variable_coefficients_keep_the_actual_average(name):
    x = torch.arange(m.BLOCKS, dtype=torch.float32)[None] / (m.BLOCKS - 1)
    assert run.mean_strength(name, x) == math.fsum(x[0].tolist()) / m.BLOCKS
    for invalid in (-.0001, 1.001, math.inf, math.nan):
        y = x.clone()
        y[0, 70] = invalid
        with pytest.raises(ArithmeticError, match="learned block"):
            run.mean_strength(name, y)


@pytest.mark.parametrize("name,size,dtype", [
    ("unknown", 107, torch.float32), ("quarter", 0, torch.float32),
    ("level", 106, torch.float32), ("full", 108, torch.float32), ("acoustic", 107, torch.float64)])
def test_strength_summary_rejects_invalid_layout(name, size, dtype):
    with pytest.raises(ValueError, match="transfer coefficients"):
        run.mean_strength(name, torch.ones((1, size), dtype=dtype))


def example(kind="natural"):
    target = [12.]*4
    if kind.endswith("_solo"):
        target = [24. if kind == s + "_solo" else 0. for s in m.audio.ROLES]
    if kind.endswith("_absent"):
        target[m.audio.ROLES.index(kind[:-7])] = 0.
    systems = dict.fromkeys(m.SYSTEMS, 1.) if kind == "natural" else {}
    error = {k:[1., 2., .5, 1.] for k in m.SYSTEMS}
    if kind in ("other_solo", "bass_absent"):
        error["acoustic"][1] *= .5
    blocks = {k:dict(changed=5, failed=3, mean=1. if k == "full" else .25) for k in m.SYSTEMS[1:]}
    return dict(kind=kind, input_sha256="de"*32, exact_residual=True, protected=True, bypass=True,
                input=24., target=target, blocks=blocks, error=error, high=systems)


def cut():
    return {k:example(k) for k in m.audio.KINDS}


@pytest.mark.parametrize("kind", m.audio.KINDS)
def test_control_matches_every_stored_energy(kind):
    r = example(kind)
    parent = dict(input_sha256=r["input_sha256"], mix_energy=r["input"], target_energy=r["target"],
                  errors={"five":r["error"]["unchanged"]}, details={"five":[1.]},
                  exact_residual=True, vocal_bypass=True)
    run.check_baseline(kind, r, parent)
    m.validate(kind, r)
    for k, bad in (("input_sha256","10"*32), ("mix_energy", 8.), ("target_energy", [0.]*4),
                   ("errors", {"five":[0.]*4}), ("exact_residual",False), ("vocal_bypass",False)):
        with pytest.raises(ArithmeticError):
            run.check_baseline(kind, r, parent | {k:bad})
    if kind == "natural":
        with pytest.raises(ArithmeticError):
            run.check_baseline(kind, r, parent | {"details":{"five":[1.01]}})


@pytest.mark.parametrize("kind", m.audio.KINDS)
@pytest.mark.parametrize("field", ["bypass", "exact_residual", "protected", "bad_power", "high", "failed", "drums", "voice"])
def test_invalid_records_are_rejected(kind, field):
    rec = example(kind)
    if field == "bad_power":
        rec["error"]["acoustic"][1] = math.nan
    elif field == "high":
        rec["high"]["acoustic"] = float("inf")
    elif field == "failed":
        rec["blocks"]["full"]["failed"] = m.BLOCKS
    elif field in ("drums","voice"):
        rec["error"]["level"][0 if field == "drums" else 2] += .01
    else:
        rec[field] = False
    with pytest.raises(ValueError):
        m.validate(kind, rec)


@pytest.mark.parametrize("kind,stem", [("other_solo",1),("drums_solo",3),("bass_absent",1),("other_absent",3)])
def test_protected_targets_cannot_get_worse(kind, stem):
    rec = example(kind)
    rec["error"]["quarter"][stem] += 1.e-6
    with pytest.raises(ValueError, match="increased"):
        m.validate(kind, rec)


def test_pooled_before_logging_and_active_cuts_only():
    a, b = cut(), cut()
    b["natural"]["target"][1] = m.ACTIVE - 1.e-5
    b["natural"]["error"]["acoustic"][1] = 99.9
    assert m.paired([a,b], "natural", 1, "acoustic") == (2., 2.)
    b["natural"]["target"][1] = m.ACTIVE
    assert m.paired([a,b], "natural", 1, "acoustic") == (4., 101.9)
    a["other_solo"]["input"] = b["other_solo"]["input"] = 0.
    assert m.paired([a,b], "other_solo", 1, "acoustic") is None
    assert m.paired([a,b], "bass_absent", 1, "acoustic") == (4., 2.)
    assert m.paired([a,b], "natural", 1, "acoustic", high=True) == (2., 2.)


def test_whole_screen_is_independent_of_control_superiority():
    groups = {g:[[cut(),cut()] for _ in range(n)] for g,n in m.PANELS.items()}
    result = m.summarize(groups)
    assert result["qualifies"] and result["advance_learned"]
    assert result["passing"] == ["acoustic"] and all(result["added_value"].values())
    for g in m.PANELS:
        data = result["by_domain"][g]["acoustic"]["metrics"]["other_solo/bass"]
        assert data["n"] == data["wins"] == m.PANELS[g]
        assert data["mean"] == pytest.approx(10*math.log10(2))
        assert data["lower"] > 0.
    for records in groups.values():
        for pair in records:
            for passage in pair:
                for v in passage.values():
                    v["error"]["level"] = v["error"]["acoustic"].copy()
    tied = m.summarize(groups)
    assert tied["qualifies"] and not tied["advance_learned"] and not tied["added_value"]["level"]
    groups["studio"][3][0]["natural"]["error"]["acoustic"][1] = 3.
    failed = m.summarize(groups)
    assert not failed["qualifies"]
    assert "natural/bass/quality" in failed["by_domain"]["studio"]["acoustic"]["failures"]
    groups["studio"].pop()
    with pytest.raises(ValueError):
        m.summarize(groups)


@pytest.mark.parametrize("metric,field,below", [
    ("other_solo/bass", "pooled", .4999), ("other_solo/bass", "mean", .0999),
    ("other_solo/bass", "lower", 0.), ("other_solo/bass", "wins", 23),
    ("bass_absent/bass", "pooled", .0999), ("bass_absent/bass", "lower", 0.),
    ("natural/high", "pooled", -.101), ("natural/other", "mean", -.021),
    ("natural/bass", "worst", -.501), ("bass_solo/other", "worst", -2.e-9),
    ("other_absent/bass", "mean", -.0501), ("drums_absent/bass", "mean", -.051),
    ("natural/bass", "n", 24)])
def test_independent_failure_triggers(metric, field, below):
    record = {metric:dict(n=40, mean=.1, lower=.001, upper=.5, pooled=.5, wins=24, worst=0.)}
    assert m.limits(record) == []
    record[metric][field] = below
    assert m.limits(record)


def test_average_and_pooled_changes_are_different():
    rng = np.random.default_rng(2026)
    draws = {2:rng.integers(2, size=(m.REPS,2))}
    stats = m.stats([None,(1., .1),(100.,110.)], draws)
    assert stats["mean"] > 0. and stats["pooled"] < 0. and stats["lower"] < 0.
    assert m.stats([None], {})["n"] == 0


def test_recovery_digest_includes_all_directions_and_is_independent_of_serialization_order():
    row = cut()
    first = run.record_digest(row)
    assert run.record_digest(dict(reversed(list(row.items())))) == first
    row["other_solo"]["error"]["full"][1] *= .7
    assert run.record_digest(row) != first
    row["other_solo"]["input"] = math.nan
    with pytest.raises(ValueError):
        run.record_digest(row)
