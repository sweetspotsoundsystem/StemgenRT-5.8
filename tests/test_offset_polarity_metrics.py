"""Check paired scores, historical controls and the native comparison without a CUDA fit."""
import copy
import math

import numpy as np
import pytest

from stemgenrt import offset_polarity_evaluation as job
from stemgenrt import offset_polarity_metrics as metrics

ARMS = job.SYSTEMS
HASH = "7890abcdeffedcba" * 4
SIZE = 4 * 2 * 153600


def measurement():
    return dict(frames=31744, exact_residual=True, mix_energy=50.,
                target_energy=[2., 8., 10., 12.], errors={a: [1.] * 4 for a in ARMS},
                source_sha256={a: HASH for a in ARMS})


def native_controls():
    return {f"{i:03d}/{k}": {a: dict(samples=SIZE, outside=0, peak=0., native_sha256=HASH,
                                     cuda_sha256=HASH) for a in ARMS}
            for i in (0, 64, 92) for k in ("natural", "bass_solo", "vocals_solo", "vocals_absent")}


def history(items):
    return {"controls": {k: copy.deepcopy(v) for k, v in items.items() if not k.endswith("/bass_solo")}}


def panel():
    sources = ["commercial_training"] * 64 + ["moisesdb_train"] * 28 + ["musdb18hq_train"] * 48
    return [dict(id=f"item{i}", artist=f"artist{i//2}", offset=0, frames=153600, root=r)
            for i, r in enumerate(sources)]


def interest():
    stats = dict(n=20, wins=12, mean=.010, ci95=[1.e-9, .014], worst=-.50)
    main = {k: stats.copy() for k in metrics.METRICS}
    return {"signed_vs_released": main, "signed_vs_equal": {"four_stems": dict(stats, mean=.005)}}


def test_admission_exact_thresholds():
    values = interest()
    for k in metrics.ROLES:
        values["signed_vs_released"][k]["mean"] = -.01
    for k in metrics.KINDS[1:]:
        values["signed_vs_released"][k]["mean"] = -.03
    assert all(metrics.criteria(values).values())


@pytest.mark.parametrize("key", ("signed_vs_released", "signed_vs_equal"))
@pytest.mark.parametrize("field,value", (("mean", .0049999), ("ci95", [0., .025]), ("n", 19)))
def test_both_primary_contrasts_are_required(key, field, value):
    values = interest()
    values[key]["four_stems"][field] = value
    assert not metrics.criteria(values)[key.split("_vs_")[1]]


@pytest.mark.parametrize("key", metrics.METRICS)
@pytest.mark.parametrize("too_few", (True, False))
def test_each_safety_constraint_matters(key, too_few):
    values = interest()
    item = values["signed_vs_released"][key]
    if too_few:
        item["n"] = 19
    elif key == "four_stems":
        item["wins"] = 11
    elif key in metrics.ROLES:
        item["mean"] = -.010001
    else:
        item["mean"] = -.030001
    assert not all(metrics.criteria(values).values())


@pytest.mark.parametrize("key", metrics.KINDS[1:])
def test_one_bad_intervention_fails(key):
    values = interest()
    values["signed_vs_released"][key]["worst"] = -.500001
    assert not metrics.criteria(values)["exposures"]


def test_summarize_all_260_artist_contrasts():
    item = measurement()
    item["errors"]["signed"] = [.8] * 4
    records = [{k: item for k in metrics.KINDS}] * 140
    result = metrics.summarize(panel(), records)
    expected = 10. * math.log10((1. + 5.e-7) / (.8 + 5.e-7))
    for name, count in (("studio", 38), ("commercial", 32)):
        group = result[name]
        assert group["passed"] and group["artists"] == count
        pairs = group["comparisons"]
        assert len(pairs) == 10 and sum(map(len, pairs.values())) == 130
        for entry in pairs["signed_vs_released"].values():
            assert entry["n"] == entry["wins"] == count
            assert entry["mean"] == pytest.approx(expected)
        assert pairs["negative_vs_released"]["four_stems"]["wins"] == 0


@pytest.mark.parametrize("lost", metrics.KINDS)
def test_missing_inputs(lost):
    items = [{k: measurement() for k in metrics.KINDS} for _ in range(140)]
    del items[91][lost]
    with pytest.raises(ValueError):
        metrics.summarize(panel(), items)


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("field", ("errors", "source_sha256"))
def test_all_estimates_have_scores_and_hashes(arm, field):
    row = measurement()
    metrics.validate_measurement(row)
    del row[field][arm]
    with pytest.raises(ValueError):
        metrics.validate_measurement(row)


@pytest.mark.parametrize("field,value", (("frames", 31744.), ("frames", 31743), ("exact_residual", 1),
                                         ("mix_energy", math.inf), ("mix_energy", True),
                                         ("target_energy", [0., 0., 0.]), ("target_energy", [-1.] * 4)))
def test_reject_measurement(field, value):
    with pytest.raises(ValueError):
        metrics.validate_measurement(dict(measurement(), **{field: value}))


@pytest.mark.parametrize("value", (None, "A" * 64, "g" * 64, HASH + "0", "0" * 63, 1))
def test_bad_hash(value):
    row = measurement()
    row["source_sha256"]["signed"] = value
    with pytest.raises(ValueError):
        metrics.validate_measurement(row)


@pytest.mark.parametrize("arm", job.CONTROLS)
@pytest.mark.parametrize("field,value", (("errors", [3.] * 4), ("source_sha256", "5" * 64)))
def test_changed_control(arm, field, value):
    fresh, old = measurement(), measurement()
    job.match_history(fresh, old)
    fresh[field][arm] = value
    with pytest.raises(ArithmeticError):
        job.match_history(fresh, old)


@pytest.mark.parametrize("key", ("frames", "exact_residual", "mix_energy", "target_energy"))
def test_edited_target(key):
    fresh, old = measurement(), measurement()
    fresh[key] = None
    with pytest.raises(ArithmeticError):
        job.match_history(fresh, old)


@pytest.mark.parametrize("arm", ARMS)
def test_native_sample_count_and_one_crossing(arm):
    values = native_controls()
    totals = job.summarize_native(values)
    assert sum(x["samples"] for x in totals.values()) == 117964800
    assert all(x["outside"] == x["peak"] == 0 for x in totals.values())
    values["092/bass_solo"][arm].update(peak=2.1e-5, outside=1)
    assert job.summarize_native(values)[arm] == dict(samples=SIZE * 12, peak=2.1e-5, outside=1)


@pytest.mark.parametrize("key", tuple(native_controls()))
def test_all_native_inputs_checked(key):
    values = native_controls()
    del values[key]
    with pytest.raises(ValueError):
        job.summarize_native(values)


@pytest.mark.parametrize("key,value", (("samples", SIZE - 1), ("samples", float(SIZE)), ("outside", True),
                                       ("outside", -1), ("outside", 1), ("outside", SIZE + 1),
                                       ("peak", math.nan), ("peak", math.inf), ("peak", -1.),
                                       ("native_sha256", "q" * 64), ("cuda_sha256", HASH[:-1])))
def test_invalid_playback(key, value):
    values = native_controls()
    values["064/natural"]["negative"][key] = value
    with pytest.raises(ValueError):
        job.summarize_native(values)


@pytest.mark.parametrize("arm", job.CONTROLS)
@pytest.mark.parametrize("key", ("native_sha256", "cuda_sha256", "peak"))
def test_match_previous_native(arm, key):
    values = native_controls()
    old = history(values)
    job.verify_native_history(values, old)
    values["000/vocals_absent"][arm][key] = 1.e-9 if key == "peak" else "7" * 64
    with pytest.raises(ArithmeticError):
        job.verify_native_history(values, old)


def test_no_earlier_baseline():
    values = native_controls()
    old = history(values)
    del old["controls"]["064/vocals_solo"]
    with pytest.raises(ArithmeticError):
        job.verify_native_history(values, old)


def test_absolute_plus_relative_limit_uses_gpu_magnitude():
    y = np.array([0., .1, .5, 1.], dtype=np.float32)
    x = y + np.array([1.9e-5, 4.1e-5, 1.1e-4, 2.3e-4], dtype=np.float32)
    result = job.prior.compare(x, y)
    assert result["outside"] == 2 and result["samples"] == 4


def test_identity_is_not_authority_and_no_cpu_fallback(monkeypatch):
    monkeypatch.setattr(job.torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="identity"):
        job.require_cuda({"identity_check_only": True})
    with pytest.raises(RuntimeError, match="GPU"):
        job.require_cuda({"gpu_uuid": "skipped"})
