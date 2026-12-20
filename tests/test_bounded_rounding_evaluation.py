"""Count every joint outcome, including partial tails and newly introduced exceptions."""
from copy import deepcopy

import numpy as np
import pytest

from stemgenrt import bounded_rounding_evaluation as job


def zero(n, ids):
    layout = job.playback.layouts(n, len(ids))
    data = {key: np.zeros(shape, dtype=dtype) for key, (dtype, shape) in layout.items()}
    data["indices"][:] = ids
    return data


def physical_controls():
    rows = []
    for i, n in enumerate(job.source.FRAMES):
        initial = job.source.OUTSIDE[i]
        repaired = 129 if i == 0 else (initial if i >= 4 else 0)
        results = {}
        effects = {}
        for key, count in zip(job.ARMS, (initial, repaired, 0, 0), strict=True):
            results[key] = dict(samples=n*8, peak=.0002 if count else 0., outside=count)
            effects[key] = dict(retained=min(count, repaired), added=max(count-repaired, 0),
                                removed=max(repaired-count, 0))
        rows.append(dict(index=i, comparison=results, relative_to_repaired=effects))
    return rows


@pytest.mark.parametrize("length", (16, 128, 1024, 1025, 2048, 32768, 32769, 32784, 65536, 65847))
@pytest.mark.parametrize("stem", range(4))
def test_joint_outcomes(length, stem):
    ids = sorted({0, (length-1)//1024})
    host = zero(length, ids)
    gpu = zero(length, ids)
    group = np.arange(16)
    for bit, arm in enumerate(job.ARMS):
        target = host["inward"] if not bit else host[arm][0]
        target[stem, 1, :16] = (group >> bit & 1)*1.e-4
    report = job.compare(host, gpu)
    for j, bins in enumerate(report["by_stem"]):
        assert sum(bins) == 2*length
        assert bins[0] == 2*length-(15 if j==stem else 0)
        assert bins[1:] == [int(j==stem)]*15
    for bit, arm in enumerate(job.ARMS):
        assert report["comparison"][arm]["outside"] == 8
        assert report["comparison"][arm]["samples"] == 8*length
        assert report["positions"][arm] == dict(first=1 << bit, last=15)
        counts = report["relative_to_repaired"][arm]
        change = 0 if bit==1 else 4
        assert counts == dict(added=change, removed=change, retained=8-change)


@pytest.mark.parametrize("n", (1, 2, 1023, 1024, 1025, 4095, 32767, 32768, 32769, 65537))
@pytest.mark.parametrize("key", job.ARMS)
def test_last_value(n, key):
    ids = [(n-1)//1024]
    a = zero(n, ids)
    b = zero(n, ids)
    if key == "inward":
        b["inward"][2, 0, -1] = .0001
    else:
        b[key][0, 2, 0, (n-1)%1024] = .0001
    results = job.compare(a, b)
    for arm in job.ARMS:
        expected = int(arm == key)
        first = n-1 if expected else None
        assert results["comparison"][arm]["outside"] == expected
        assert results["positions"][arm] == dict(first=first, last=first)
        assert sum(results["by_stem"][2]) == n*2


@pytest.mark.parametrize("n", (1, 7, 1024, 3079, 32768, 33792, 65537))
def test_contiguous_expansion(n):
    rng = np.random.default_rng(507)
    ids = list(range(0, (n+1023)//1024, 2))
    data = zero(n, ids)
    for key in job.ARMS:
        data[key][:] = rng.standard_normal(data[key].shape).astype("f")
        if key != "inward":
            data[key][-1, ..., n-ids[-1]*1024:] = 0
    for arm in job.ARMS:
        parts = [job.masks(data, t, min(n, t+32768))[arm] for t in range(0, n, 32768)]
        assert np.concatenate(parts, -1).tobytes() == job.playback.expand(data, arm).tobytes()


def test_the_threshold_uses_cuda_magnitude():
    a, b = zero(4, []), zero(4, [])
    b["inward"][2, 0] = [0., .1, .5, 1.]
    a["inward"][2, 0] = b["inward"][2, 0] + np.array([2.1e-5, 3.9e-5, .0001, .00023], dtype="f")
    result = job.compare(a, b)
    assert result["by_stem"][2][15] == 2
    assert all(t["outside"] == 2 for t in result["comparison"].values())


@pytest.mark.parametrize("left,right", ((1, 144), (-1024, 0), (0, 1030), (0, 0), (1024, 1024)))
def test_incorrect_partial_block(left, right):
    with pytest.raises(ValueError):
        job.masks(zero(1024, []), left, right)


@pytest.mark.parametrize("index", range(10))
def test_one_crossing_disqualifies_primary(index):
    data = physical_controls()
    result = job.decision(data)
    assert result["numerical_pass"] and result["repeat_pass"]
    assert result["totals"]["inward"]["outside"] == 32107
    assert all(t["samples"] == 838704400 for t in result["totals"].values())
    data[index]["comparison"]["normal"]["outside"] = 1
    data[index]["relative_to_repaired"]["normal"]["added"] = 1
    result = job.decision(data)
    assert not result["numerical_pass"] and result["repeat_pass"]


@pytest.mark.parametrize("index", range(10))
def test_complete_comparison_required(index):
    data = physical_controls()
    shortened = deepcopy(data)
    del shortened[index]
    with pytest.raises(ValueError):
        job.decision(shortened)
    data[index]["comparison"]["inward"]["outside"] += 1
    with pytest.raises(ValueError):
        job.decision(data)


@pytest.mark.parametrize("index", range(4))
def test_previous_repair_must_match(index):
    rows = physical_controls()
    rows[index]["comparison"]["repaired"]["outside"] += 1
    with pytest.raises(ValueError):
        job.decision(rows)


@pytest.mark.parametrize("arm", job.ARMS)
def test_wrong_frame_count(arm):
    rows = physical_controls()
    rows[-1]["comparison"][arm]["samples"] -= 1
    with pytest.raises(ArithmeticError):
        job.decision(rows)


@pytest.mark.parametrize("mutation", ("audio", "hash", "input", "receipt"))
def test_exact_residual_and_transport(mutation):
    host = zero(2001, [])
    dry = np.zeros((2, 2001), dtype="f")
    truth = [None]*4
    receipt = dict(transport=job.playback.descriptor(host), input_sha256=job.native.digest(dry),
                   outputs={k: dict(hashes=job.native.stereo(host["inward"])) for k in job.ARMS})
    assert job.authenticate(dry, host, receipt, truth) == {k: [0.]*4 for k in job.ARMS}
    if mutation == "audio":
        host["inward"][0, 0, 0] = .25
    elif mutation == "hash":
        receipt["outputs"]["repeat"]["hashes"]["bass"] = "0"*64
    elif mutation == "input":
        dry[0, 1] = .02
    else:
        receipt["transport"]["bytes"] -= 1
    with pytest.raises((ValueError, ArithmeticError)):
        job.authenticate(dry, host, receipt, truth)


def test_identity_cannot_start_real_evaluation():
    with pytest.raises(RuntimeError, match="identity"):
        job.require_cuda({"identity_check_only": True})
