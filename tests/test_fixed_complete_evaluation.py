"""Check record identity, device restrictions and complete-playback scheduling."""
import copy
from pathlib import Path
import pytest
import torch

from stemgenrt import fixed_complete as audio
from stemgenrt import fixed_complete_evaluation as job
from stemgenrt import fixed_complete_metrics as scores
from stemgenrt.peer_readout_training import save, sha


def minimal_plan():
    return dict(gpu_uuid="test-device", schema=scores.RULE["schema"], score_device="cuda",
                optimizer_updates=0, analytic_fits=0, fit_device=None, workers=1, batch_size=1,
                objective=copy.deepcopy(scores.RULE), seed=scores.RULE["seed"], stop_files=[])


@pytest.mark.parametrize("field,value", [
    ("schema", "anything"), ("score_device", "cpu"), ("fit_device", "cpu"),
    ("workers", 2), ("batch_size", 2), ("seed", 101), ("optimizer_updates", 1),
    ("optimizer_updates", False), ("analytic_fits", 1), ("analytic_fits", 0.)])
def test_plan_rejection(tmp_path, field, value):
    p = minimal_plan()
    p[field] = value
    path = tmp_path / "plan.json"
    save(path, p)
    with pytest.raises(ValueError):
        job.validate(p, path, sha(path))


@pytest.mark.parametrize("field", list(scores.RULE))
def test_every_study_setting(tmp_path, field):
    p = minimal_plan()
    p["objective"][field] = "altered"
    path = tmp_path / "plan.json"
    save(path, p)
    with pytest.raises(ValueError):
        job.validate(p, path, sha(path))


@pytest.mark.parametrize("field", ["device", "reference_sha256", "item_sha256", "endpoint_sha256",
                                  "group", "index", "plan_sha256", "content_sha256", "record", "other"])
def test_artist_binding_even_rehashed(field):
    p = dict(reverse_endpoint=dict(sha256="4" * 64), reference=dict(path="folder/result.json"),
             input_bindings={str(Path("folder/studio/003.json")): "a" * 64})
    info = job.metadata(p, "2" * 64, "studio", 3, dict(artist="test"), "studio/003.json")
    doc = info | dict(record={})
    doc["content_sha256"] = job.fingerprint(doc)
    doc[field] = "changed"
    if field not in ("record", "content_sha256"):
        doc["content_sha256"] = job.fingerprint({k: v for k, v in doc.items() if k != "content_sha256"})
    with pytest.raises(ValueError):
        job.checked(doc, info, {})


def test_rejected_without_gpu(monkeypatch, tmp_path):
    p = minimal_plan()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", p["gpu_uuid"])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError):
        audio.measure(p, None, None, None, None, None)
    with pytest.raises(RuntimeError):
        job.evaluate(p, "1" * 64, tmp_path, {}, {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(RuntimeError):
        audio.measure(p, None, None, None, None, None)
    assert not list(tmp_path.iterdir())


def test_pause_and_plan_identity(tmp_path):
    p = minimal_plan()
    path = tmp_path / "plan.json"
    stop = tmp_path / "stop"
    p["stop_files"] = [str(stop)]
    save(path, p)
    with pytest.raises(ValueError):
        job.validate(p, path, "0" * 64)
    with pytest.raises(ValueError):
        job.validate(p | dict(extra=True), path, sha(path))
    stop.touch()
    with pytest.raises(SystemExit):
        job.validate(p, path, sha(path))
    with pytest.raises(SystemExit):
        audio.measure(p, None, None, None, None, None)


def test_three_independent_digest_checks(tmp_path):
    path = tmp_path / "file.json"
    save(path, dict(valid=True))
    entry = dict(path=str(path), sha256=sha(path))
    inputs = {str(path): sha(path)}
    assert job.bound(entry, sha(path), inputs) == dict(valid=True)
    old = sha(path)
    for item, control, refs in [(entry, "8"*64, inputs), (entry, old, {}),
                                (entry | dict(sha256="0"*64), old, inputs)]:
        with pytest.raises(ValueError):
            job.bound(item, control, refs)
    save(path, dict(valid=False))
    with pytest.raises(ValueError):
        job.bound(entry, old, inputs)


def test_all_artists_and_lengths_required():
    with pytest.raises(ValueError):
        scores.summarize({})
    for group, n in scores.RULE["groups"].items():
        with pytest.raises(ValueError):
            scores.panel(group, [])
        with pytest.raises(ValueError):
            scores.panel(group, [("fixture", dict(frames=1))] * n)


@pytest.mark.parametrize("n,qualifies", [(0, True), (24, True), (25, False), (49, False)])
def test_count_over_all_groups(monkeypatch, n, qualifies):
    def panel(group, rows):
        return dict(before={"studio": 8, "commercial": 28, "external": 13}[group],
                    after=n if group == "external" else 0, frames=scores.RULE["group_frames"][group],
                    criteria=dict(whole=True, local=True))
    monkeypatch.setattr(scores, "panel", panel)
    result = scores.summarize(scores.RULE["groups"])
    assert result["fewer"] == result["qualifies"] == qualifies
    assert result["after"] == n and result["before"] == 49
