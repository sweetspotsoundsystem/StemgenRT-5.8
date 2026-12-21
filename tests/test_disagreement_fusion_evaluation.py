"""Development comparison on deterministic synthetic observations."""
from copy import deepcopy
import math
import pytest

from stemgenrt import disagreement_fusion_metrics as scores
from stemgenrt import disagreement_fusion_evaluation as job


def view():
    keys = scores.ARMS
    return dict(frames=55296, mix_energy=100., target_energy=[35., 20., 10., 10.], exact_residual=True,
                raw_sha256="e"*64, hashes={k: str(i)*64 for i, k in enumerate(keys)},
                drum_hashes={k: "a"*64 for k in keys}, errors={k: [2., 1., 1., 1.] for k in keys},
                proofs={k: dict(blocks=54, changed_blocks=4, source_inequalities=432, violations=0)
                        for k in keys if k != "released"})


def previous(row):
    before = deepcopy(row)
    before["hashes"]["raw"] = row["raw_sha256"]
    return before


@pytest.mark.parametrize("arm", scores.ARMS)
@pytest.mark.parametrize("field", ["drum_hashes", "hashes", "errors"])
def test_every_render_and_drum_hash(arm, field):
    v = view()
    old = previous(v)
    v[field][arm] = [0., 0., 0., 0.] if field == "errors" else "invalid"
    with pytest.raises((ValueError, ArithmeticError)):
        job.match(v, old, "natural")


@pytest.mark.parametrize("kind", scores.KINDS[1:])
@pytest.mark.parametrize("arm", scores.ARMS[1:])
def test_each_physical_intervention(kind, arm):
    v = view()
    scores.validate_view(kind, v)
    index = scores.ROLES.index(kind.split("_")[0])
    v["errors"][arm][index] += .1
    with pytest.raises((ValueError, ArithmeticError)):
        scores.validate_view(kind, v)


@pytest.mark.parametrize("arm", scores.ARMS[1:])
@pytest.mark.parametrize("field,value", [("blocks", 53), ("source_inequalities", 431), ("violations", 1),
                                         ("changed_blocks", -1), ("changed_blocks", 55), ("changed_blocks", True)])
def test_every_protection_requirement(arm, field, value):
    v = view()
    v["proofs"][arm][field] = value
    with pytest.raises(ValueError):
        scores.validate_view("natural", v)


@pytest.mark.parametrize("field", ["target_energy", "raw_sha256", "mix_energy", "fixed_error",
                                    "released_error", "fixed_hash", "released_hash", "proof"])
def test_authenticated_values_against_earlier_fixed_control(field):
    v = view()
    old = previous(v)
    job.match(v, old, "natural")
    if field in ("target_energy", "mix_energy"):
        old[field] = 0.
    elif field == "raw_sha256":
        old["hashes"]["raw"] = "0" * 64
    elif field == "proof":
        old["proofs"]["fixed"]["changed_blocks"] += 1
    else:
        name, item = field.split("_")
        if item == "error":
            old["errors"][name][1] += 1.
        else:
            old["hashes"][name] = "d"*64
    with pytest.raises(ArithmeticError):
        job.match(v, old, "natural")


@pytest.mark.parametrize("arm", scores.ARMS)
@pytest.mark.parametrize("stem", range(4))
@pytest.mark.parametrize("bad", [-1., float("inf"), float("nan"), False])
def test_invalid_energies(arm, stem, bad):
    v = view()
    v["errors"][arm][stem] = bad
    with pytest.raises(ValueError):
        scores.validate_view("natural", v)


def table():
    out = {}
    for a, b in scores.PAIRS:
        key = a + "_vs_" + b
        out[key] = {s: dict(mean=.012, lower=.001, worst=.001, n=20) for s in scores.MEASURES}
        out[key]["drums"].update(mean=0., lower=0., worst=0.)
    return out


@pytest.mark.parametrize("reference,metric,field,invalid,test", [
    ("constant", "four_stems", "mean", 0., "controls"),
    ("reverse_size", "four_stems", "mean", 0., "controls"),
    ("fixed", "four_stems", "mean", .002999, "increment"),
    ("fixed", "four_stems", "lower", 0., "increment"),
    ("released", "four_stems", "mean", .0099, "gain"),
    ("released", "four_stems", "lower", 0., "gain"),
    ("released", "drums", "worst", -.001, "equal_drums"),
    *(("released", k, "n", 19, "coverage") for k in scores.MEASURES),
    *(("fixed", k, "worst", -.0501, "retained") for k in scores.ROLES[1:]),
    *(("fixed", k, "mean", -.0031, "retained") for k in scores.ROLES[1:]),
    *(("released", k, "mean", -.00001, "no_stem_regression") for k in scores.ROLES[1:]),
    *(("released", k, "worst", -1.e-8, "physical") for k in scores.KINDS[1:])])
def test_quality_limits(reference, metric, field, invalid, test):
    data = table()
    assert all(scores.decision(data, 51, 1000).values())
    data["disagreement_vs_" + reference][metric][field] = invalid
    assert [k for k, ok in scores.decision(data, 51, 1000).items() if not ok] == [test]


def test_inclusive_and_strict_limits():
    t = table()
    t["disagreement_vs_fixed"]["four_stems"]["mean"] = .003
    t["disagreement_vs_fixed"]["other"].update(mean=-.003, worst=-.05)
    t["disagreement_vs_released"]["four_stems"]["mean"] = .01
    assert all(scores.decision(t, 51, 1000).values())
    assert not scores.decision(t, 50, 1000)["changed"]


def test_identical_artist_draws_and_collection_balance():
    cache = {}
    values = {"first": [1., 2., 3.], "second": [4.]}
    studio = scores.summarize_cells(values, True, cache)
    commercial = scores.summarize_cells(values, False, cache)
    assert studio["mean"] == 3. and commercial["mean"] == 2.5
    assert len(cache) == 1 and (3, 1) in cache
    assert scores.summarize_cells(values, True, {}) == studio
    assert scores.summarize_cells(values, False, {}) == commercial
    with pytest.raises(ValueError):
        scores.summarize_cells({"missing": []}, True, cache)
    with pytest.raises(ArithmeticError):
        scores.summarize_cells({"invalid": [math.nan]}, True, cache)


def test_domains_cannot_be_skipped():
    with pytest.raises(ValueError):
        scores.summarize({"studio": []})
    with pytest.raises(ValueError):
        scores.summarize({"studio": [], "commercial": []})
