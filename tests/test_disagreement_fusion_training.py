"""The fit and its replay must never perform any work on a CPU tensor."""
from copy import deepcopy
import hashlib
import json

import pytest
import torch

from stemgenrt import disagreement_fusion_training as train
from stemgenrt import disagreement_fusion_evaluation as job
from stemgenrt import disagreement_fusion_metrics as scores
from stemgenrt.peer_readout_training import save, sha


def doc():
    return dict(schema=scores.RULE["schema"], seed=scores.RULE["seed"], objective=deepcopy(scores.RULE),
                stop_files=[], fit_device="cuda", score_device="cuda", workers=1, batch_size=1,
                analytic_fits=3, optimizer_updates=0, gpu_uuid="unavailable")


@pytest.mark.parametrize("width", [1, 6, 9, 12, 24])
def test_fails_before_any_equation_or_solve(width, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("CPU solve attempted")
    monkeypatch.setattr(torch.linalg, "solve_ex", unexpected)
    vector = torch.zeros(width, dtype=torch.float64)
    with pytest.raises(RuntimeError):
        train.solve(torch.eye(width), vector, torch.tensor(.001))
    with pytest.raises(RuntimeError):
        train.equations(vector, vector, vector, vector)
    with pytest.raises(RuntimeError):
        next(train.systems(vector, vector, vector, vector, vector))
    with pytest.raises(RuntimeError):
        train._restore({}, "unset", {"test": vector}, [])


@pytest.mark.parametrize("gpu", [False, True])
@pytest.mark.parametrize("mode", [False, True])
def test_no_fallback_on_absent_or_unbound_device(tmp_path, monkeypatch, gpu, mode):
    p = doc()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: gpu)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: int(gpu))
    with pytest.raises(RuntimeError):
        train.fit(p, "unused", tmp_path, None, [], replay=mode)
    with pytest.raises(RuntimeError):
        job.evaluate(p, "unused", tmp_path, {})
    with pytest.raises(RuntimeError):
        train.endpoint(p, "unused", {}, tmp_path / "state.json")
    assert not list(tmp_path.iterdir())


def test_stop_precedes_setup(tmp_path):
    p = doc()
    flag = tmp_path / "stop"
    flag.touch()
    p["stop_files"] = [str(flag)]
    with pytest.raises(SystemExit):
        train.fit(p, "unused", tmp_path, None, [], replay=False)
    with pytest.raises(SystemExit):
        job.load_endpoint(p, "unused", tmp_path)
    assert list(tmp_path.iterdir()) == [flag]


@pytest.mark.parametrize("key", list(scores.RULE))
def test_frozen_settings(tmp_path, key):
    p = doc()
    p["objective"][key] = "tampered"
    path = tmp_path / "study.json"
    save(path, p)
    with pytest.raises(ValueError):
        job.validate(p, path, sha(path))


@pytest.mark.parametrize("key,value", [("schema", "old"), ("seed", 2), ("fit_device", "cpu"),
                                       ("score_device", "cpu"), ("workers", 2), ("batch_size", 2),
                                       ("analytic_fits", 0), ("optimizer_updates", True),
                                       ("optimizer_updates", 1), ("optimizer_updates", 0.)])
def test_plan_identity(tmp_path, key, value):
    p = doc() | {key: value}
    path = tmp_path / "study.json"
    save(path, p)
    with pytest.raises(ValueError):
        job.validate(p, path, sha(path))


def test_physical_training_inputs():
    t = torch.linspace(0., 1., 40).view(2, 20)
    media = {key: (j + 1) * t for j, key in enumerate(train.earlier.ROLES)}
    truth = torch.stack(list(media.values()))
    media["mixture"] = truth.sum(0)
    signals = list(train.physical(media))
    assert [k for k, wave, refs in signals] == list(scores.KINDS[:7])
    for kind, wave, references in signals:
        if kind == "natural":
            assert torch.equal(wave, media["mixture"]) and torch.equal(truth, references)
        elif kind.endswith("_solo"):
            number = train.earlier.ROLES.index(kind.split("_")[0])
            assert torch.equal(wave, truth[number]) and torch.equal(references[number], wave)
            assert torch.equal(references.sum(0), wave)
        else:
            number = train.earlier.ROLES.index(kind.split("_")[0])
            assert torch.equal(wave, media["mixture"] - truth[number])
            assert torch.count_nonzero(references[number]) == 0
            for j in set(range(4)) - {number}:
                assert torch.equal(references[j], truth[j])


def test_hash_matches_canonical_serialization():
    raw = dict(z="value", a=[1, 2])
    assert job.fingerprint(raw) == hashlib.sha256(json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    with pytest.raises(ValueError):
        job.fingerprint(dict(q=float("nan")))


def test_file_identity_requires_all_digests(tmp_path):
    path = tmp_path / "inputs.json"
    save(path, dict(samples=3))
    item = dict(path=str(path), sha256=sha(path))
    refs = {str(path): sha(path)}
    assert job.bound(item, refs, sha(path)) == dict(samples=3)
    with pytest.raises(ValueError):
        job.bound(item, refs, "a"*64)
    with pytest.raises(ValueError):
        job.bound(item, {})
    save(path, dict(samples=2))
    with pytest.raises(ValueError):
        job.bound(item, refs)


@pytest.mark.parametrize("mutate", ["valid", "root", "item", "artist", "order", "equal_id",
                                     "equal_artist", "two_cuts", "repeated_cut", "wrong_size"])
def test_distinct_artist_and_clip_selection(monkeypatch, mutate):
    artists = [dict(artist=str(i), root="commercial_training" if i < 32 else "studio",
                    clips=[dict(artist=str(i), id=i)]) for i in range(64)]
    held = {group: [dict(artist=group + str(i), id=group + str(i), offsets=[2, 4]) for i in range(n)]
            for group, n in scores.RULE["development"].items()}
    a, b = artists[0], held["studio"][0]
    p = dict(input_bindings={}, held=deepcopy(held), fusion_addresses=1, inward_addresses=2)
    if mutate == "root":
        a["root"] = "studio"
    if mutate == "item":
        a["clips"][0]["artist"] = "other"
    if mutate == "artist":
        a["artist"] = a["clips"][0]["artist"] = "1"
    if mutate == "order":
        p["held"]["studio"].reverse()
    if mutate == "equal_id":
        a["clips"][0]["id"] = b["id"]
    if mutate == "equal_artist":
        a["artist"] = a["clips"][0]["artist"] = b["artist"]
    if mutate == "two_cuts":
        a["clips"].append(dict(a["clips"][0]))
    if mutate == "repeated_cut":
        b["offsets"][1] = 2
    if mutate == "wrong_size":
        held["studio"].pop()
    monkeypatch.setattr(job, "bound", lambda item, data: dict(fit=artists, held=held))
    if mutate == "valid":
        assert job.addresses(p, p, p) == artists
    else:
        with pytest.raises(ValueError):
            job.addresses(p, p, p)
