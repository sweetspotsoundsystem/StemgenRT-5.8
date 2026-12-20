"""Small synthetic energy fixtures. The real separator runs only on the registered GPU."""
import base64
from copy import deepcopy
import hashlib
import math

import numpy as np
import pytest

from stemgenrt import fixed_complete as audio
from stemgenrt import fixed_complete_metrics as scores


def proof(n):
    count = (n + 1023) // 1024
    return dict(blocks=count, changed_blocks=count, source_inequalities=count * 8, violations=0)


def digest(tag):
    return hashlib.sha256(str(tag).encode()).hexdigest()


def example(n=audio.STEP + 1):
    count = (n + audio.STEP - 1) // audio.STEP
    levels = np.tile([100., 9., 8., 7., 6., 4., 4., 4., 4., 4.01, 3.9, 3.8, 3.9, 4., 3.9, 3.8, 3.9],
                     (count, 1))
    t = levels.cumsum(0)[-1].tolist()
    errors = {k: t[5:9] for k in audio.full.ARMS}
    errors["inward"] = t[9:13]
    hashes = {k: [[digest((k, i, j)) for j in range(2)] for i in range(4)] for k in audio.full.ARMS}
    old = dict(frames=n, errors=errors, hashes=hashes, mix_energy=t[0], target_energy=t[1:5],
               exact_residual=True, certificate=proof(n), legacy_certificate=proof(n))
    current = [hashes["released"][0], *hashes["inward"][1:]]
    data = dict(previous=deepcopy(old), segments=audio.encode(levels), fixed_errors=t[13:],
                fixed_hashes=deepcopy(current), exact_residual=True, bounds=proof(n))
    return old, data, levels


@pytest.mark.parametrize("n", [1, 127, 128, 1023, 1024, 1025, 32767, 32768, 32769, 65535, 65536, 65537])
def test_roundtrip_and_partial_window(n):
    old, row, array = example(n)
    assert np.array_equal(audio.verify(row, old), array)
    item = scores.observation(row, old)
    assert item["blocks"] == (n + 1023) // 1024
    assert item["changed"] == item["blocks"]
    assert all(x["active"] == n // audio.STEP for x in item["local"].values())
    assert item["metrics"]["fixed_vs_released"]["drums"] == 0.
    assert item["metrics"]["fixed_vs_released"]["four_stems"] > 0.
    assert item["metrics"]["fixed_vs_inward"]["other"] == 0.


@pytest.mark.parametrize("col", range(audio.WIDTH))
@pytest.mark.parametrize("value", [-1., float("nan"), float("inf"), -float("inf")])
def test_nonphysical_inputs_and_rehashed_corruption(col, value):
    old, data, array = example()
    array[0, col] = value
    with pytest.raises(ValueError):
        audio.encode(array)
    blob = array.astype("<f8").tobytes()
    data["segments"] = dict(data=base64.b64encode(blob).decode(), sha256=hashlib.sha256(blob).hexdigest())
    with pytest.raises(ValueError):
        audio.verify(data, old)


@pytest.mark.parametrize("col", range(audio.WIDTH))
@pytest.mark.parametrize("index", [0, 1])
def test_segment_and_tail_totals(col, index):
    old, data, array = example()
    array[index, col] += 1.
    data["segments"] = audio.encode(array)
    with pytest.raises(ValueError):
        audio.verify(data, old)


@pytest.mark.parametrize("name", audio.full.ARMS)
@pytest.mark.parametrize("stem", range(4))
@pytest.mark.parametrize("channel", range(2))
def test_every_reference_digest(name, stem, channel):
    old, data, array = example()
    data["previous"]["hashes"][name][stem][channel] = "0" * 64
    with pytest.raises(ValueError):
        audio.verify(data, old)


@pytest.mark.parametrize("name", audio.full.ARMS)
@pytest.mark.parametrize("stem", range(4))
def test_every_prior_error(name, stem):
    old, data, array = example()
    data["previous"]["errors"][name][stem] += 1.
    with pytest.raises(ValueError):
        audio.verify(data, old)


@pytest.mark.parametrize("which", ["bounds", "certificate", "legacy_certificate"])
@pytest.mark.parametrize("key,wrong", [("blocks", 1), ("blocks", True), ("violations", 1),
                                        ("source_inequalities", 0), ("changed_blocks", -1),
                                        ("changed_blocks", 34), ("blocks", 33.), ("unknown", 0)])
def test_protection_counts(which, key, wrong):
    old, data, array = example()
    if which == "bounds":
        data[which][key] = wrong
    else:
        data["previous"][which][key] = old[which][key] = wrong
    with pytest.raises(ValueError):
        audio.verify(data, old)


@pytest.mark.parametrize("bad", ["", "00", "0" * 63, "X" * 64, "F" * 64, None])
@pytest.mark.parametrize("channel", [0, 1])
@pytest.mark.parametrize("stem", range(4))
def test_digest_shape(bad, channel, stem):
    old, data, array = example()
    data["fixed_hashes"][stem][channel] = bad
    with pytest.raises(ValueError):
        audio.verify(data, old)


@pytest.mark.parametrize("bad", ["exact", "extra", "old", "kinds", "length", "content", "checksum", "record",
                                 "frames", "zero", "target", "mix", "drums", "same_totals"])
def test_invalid_energy_record(bad):
    old, data, array = example()
    if bad == "exact":
        data["exact_residual"] = False
    if bad == "extra":
        data["stale"] = 1
    if bad == "old":
        old["exact_residual"] = data["previous"]["exact_residual"] = False
    if bad == "kinds":
        del data["previous"]["hashes"]["inward"]
        del old["hashes"]["inward"]
    if bad == "length":
        data["segments"]["data"] = data["segments"]["data"][:-4]
    if bad == "content":
        data["segments"]["data"] = "*" + data["segments"]["data"][1:]
    if bad == "checksum":
        data["segments"]["sha256"] = "0" * 64
    if bad == "record":
        data["segments"]["extra"] = False
    if bad == "frames":
        old["frames"] = data["previous"]["frames"] = 32768
    if bad == "zero":
        old["frames"] = data["previous"]["frames"] = 0
    if bad == "target":
        old["target_energy"][0] = data["previous"]["target_energy"][0] = 0.
    if bad == "mix":
        old["mix_energy"] = data["previous"]["mix_energy"] = 0.
    if bad == "drums":
        data["fixed_hashes"][0][1] = "f" * 64
    if bad == "same_totals":
        array[0, 13] += 1.
        array[1, 13] -= 1.
        data["segments"] = audio.encode(array)
    with pytest.raises(ValueError):
        audio.verify(data, old)


@pytest.mark.parametrize("j", [1, 2, 3])
@pytest.mark.parametrize("frames", [32768, 32769, 65535, 65536])
@pytest.mark.parametrize("a,b", [(False, False), (False, True), (True, False), (True, True)])
def test_short_losses(j, frames, a, b):
    _, _, m = example(frames)
    m[0, j + 9] = 5. if a else 4.
    m[0, j + 13] = 5. if b else 4.
    result = scores.segment_losses(m, frames)[audio.STEMS[j]]
    assert result == dict(active=frames // 32768, earlier=int(a), fixed=int(b), both=int(a and b))


@pytest.mark.parametrize("stem", [1, 2, 3])
@pytest.mark.parametrize("kind", ["ratio", "absolute"])
@pytest.mark.parametrize("change", [-1, 0, 1])
def test_activity_at_boundary(stem, kind, change):
    _, _, m = example(32768)
    m[0, 0] = 100000. if kind == "ratio" else 100.
    limit = max(m[0, 0] * 1.e-5, 2 * audio.STEP * 1.e-6)
    m[0, stem + 1] = np.nextafter(limit, limit + change)
    assert scores.segment_losses(m, 32768)[audio.STEMS[stem]]["active"] == int(change >= 0)


def test_partial_tail_kept_out_of_local_but_in_song():
    old, data, m = example()
    m[1, 14] = 10000.
    data["segments"] = audio.encode(m)
    data["fixed_errors"][1] = float(m[:, 14].sum())
    result = scores.observation(data, old)
    assert result["metrics"]["fixed_vs_released"]["bass"] < -20.
    assert result["local"]["bass"] == dict(active=1, earlier=0, fixed=0, both=0)


def group_input():
    base = {s: dict(mean=.02, lower=.012, worst=.004, wins=100, losses=0) for s in scores.STATS}
    base["drums"] = dict(mean=0., lower=0., worst=0., wins=0, losses=0)
    local = {s: dict(active=1000, fixed=2, earlier=1, both=0) for s in scores.ROLES}
    return dict(count=100, blocks=1000, changed=51, local=local,
                stats=dict(fixed_vs_released=base, fixed_vs_inward=deepcopy(base)))


@pytest.mark.parametrize("group,stem,k,value,flag", [
    ("released", "four_stems", "lower", 0., "gain"),
    ("released", "four_stems", "mean", .009999, "gain"),
    ("released", "four_stems", "wins", 94, "wins"),
    ("inward", "four_stems", "mean", -.001001, "retained"),
    ("inward", "four_stems", "lower", -.003001, "retained"),
    ("released", "drums", "wins", 1, "equal_drums"),
    ("released", "drums", "losses", 1, "equal_drums"),
    *((group, stem, k, value, flag) for stem in scores.ROLES[1:] for group, k, value, flag in [
        ("released", "mean", -1.e-8, "nonnegative"), ("inward", "mean", -.003001, "individual"),
        ("inward", "worst", -.050001, "individual")])])
def test_each_criterion(group, stem, k, value, flag):
    d = group_input()
    assert all(scores.check_group(d).values())
    d["stats"]["fixed_vs_" + group][stem][k] = value
    assert [key for key, ok in scores.check_group(d).items() if not ok] == [flag]


@pytest.mark.parametrize("name", scores.ROLES[1:])
def test_rate_floor_and_natural_block_count(name):
    d = group_input()
    d["changed"] = 50
    assert not scores.check_group(d)["coverage"]
    d["local"][name]["fixed"] = 3
    assert not scores.check_group(d)["local"]
    d["local"][name].update(fixed=0, active=0, earlier=0)
    assert not scores.check_group(d)["local"]


def test_equal_collection_weight_and_paired_draws():
    rows = []
    for collection, value in [("a", 1.), ("a", 1.), ("b", 4.)]:
        means = {a+"_vs_"+b: {k: value for k in scores.STATS} for a, b in scores.PAIRS}
        rows.append((collection, dict(metrics=means)))
    for g in scores.RULE["groups"]:
        answer = 2. if g == "commercial" else 2.5
        for table in scores.statistics(g, rows).values():
            for entry in table.values():
                assert entry["mean"] == entry["lower"] == entry["upper"] == answer
                assert entry["wins"] == 3 and entry["losses"] == 0 and entry["worst"] == 1.


def test_exact_threshold_and_integer_wins():
    d = group_input()
    d["stats"]["fixed_vs_released"]["four_stems"].update(wins=95, mean=.01)
    d["stats"]["fixed_vs_inward"]["four_stems"].update(lower=-.003, mean=-.001)
    d["stats"]["fixed_vs_inward"]["vocals"].update(mean=-.003, worst=-.05)
    assert all(scores.check_group(d).values())
