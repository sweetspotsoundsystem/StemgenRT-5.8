"""CPU-only checks for alignment, proof coverage and the serial replay handoff."""
import copy
from io import BytesIO
import json
from types import SimpleNamespace

import numpy as np
import pytest

from stemgenrt import catalogue_native_check as study
from stemgenrt import native_origin_replay as native
from stemgenrt import verify_native_catalogue as check


def mixture(n):
    return np.random.default_rng(1207).normal(0, .04, (2, n)).astype(np.float32)


def split(wave):
    drums, bass, voice = (wave * alpha for alpha in (.3, .2, .1))
    return np.stack((drums, bass, voice, wave - ((drums + bass) + voice)))


def test_exact_binary_round_trip_on_noncontiguous_stereo():
    x = mixture(197)[:, ::-1]
    data = BytesIO()
    native.write_audio(data, x)
    assert data.getvalue() == x.tobytes()
    data.seek(0)
    assert np.array_equal(x, native.read_audio(data, x.shape))
    with pytest.raises(TypeError):
        native.write_audio(data, x.astype(np.float64))


@pytest.mark.parametrize("bad", ("truncated", "overlong", "nan"))
def test_worker_bad_output(bad):
    x = mixture(31)
    if bad == "nan":
        x[1, -1] = np.nan
    data = x.tobytes()
    encoded = {"truncated": data[:-1], "overlong": data + b"1", "nan": data}
    with pytest.raises((ValueError, EOFError, ArithmeticError)):
        native.read_audio(BytesIO(encoded[bad]), x.shape)


def test_worker_failure_is_fatal():
    x = mixture(120)
    proc = SimpleNamespace(stdin=BytesIO(), stdout=BytesIO(split(x).tobytes()), wait=lambda: 7)
    with pytest.raises(ChildProcessError):
        native.exchange(proc, x)


def test_no_gpu_visible_to_native_worker(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(RuntimeError):
        native.worker(None, None, 1, "")


def test_reordered_native_completions(monkeypatch):
    dry = mixture(391)
    waves = native.origins.origins(dry)
    calls = []

    def fake(cmd, **kwargs):
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        idx = len(calls)
        calls.append(idx)
        assert cmd[-1] == native.digest(waves[idx])
        return SimpleNamespace(stdin=BytesIO(), stdout=BytesIO(split(waves[idx]).tobytes()),
                               poll=lambda: 0, wait=lambda: 0)

    monkeypatch.setattr(native.subprocess, "Popen", fake)
    monkeypatch.setattr(native, "as_completed", lambda jobs: reversed(list(jobs)))
    out = native.render_many(waves, "unused", "test")
    assert len(calls) == 4
    expected = native.full.members(dry, split)
    result = native.origins.combine(dry, waves, out)
    assert all(np.array_equal(a, b) for a, b in zip(expected, result, strict=True))
    with pytest.raises(ValueError):
        native.render_many(waves[:-1], "unused", "test")


@pytest.mark.parametrize("n", (1, 128, 1023, 1024, 1037, 32769))
def test_both_native_proofs_include_partial_blocks(n):
    dry = mixture(n)
    single, base, fourth = native.full.members(dry, split)
    fourth[0] *= .85
    fourth[3] = dry - ((fourth[0] + fourth[1]) + fourth[2])
    stems, counts = native.stems(dry, single, base, fourth, np.full((3, 3), .2))
    checks = 8 * ((n + 1023) // 1024)
    assert counts == dict(inward=checks, legacy=checks)
    assert set(stems) == set(native.full.ARMS)
    assert all(np.array_equal(y[3], dry - ((y[0] + y[1]) + y[2])) for y in stems.values())
    assert all(len(native.stereo(y)) == 4 for y in stems.values())


@pytest.mark.parametrize("mode", ("solo", "absent", "proof"))
def test_independent_check_rejects_last_sample(mode):
    dry = np.ones((2, 1025), np.float32)
    ref = split(dry)
    modified = ref.copy()
    if mode != "proof":
        modified[1, :, -1] = -.1 if mode == "solo" else .6
    cert = dict(source_inequalities=8 if mode == "proof" else 16, violations=0, blocks=2,
                changed_blocks=1)
    with pytest.raises(ArithmeticError):
        native.verify_bounds(dry, ref, modified, cert)


def test_sample_tolerance_and_residual_are_separate():
    dry = mixture(121)
    gpu = {arm: split(dry) for arm in native.full.ARMS}
    other = copy.deepcopy(gpu)
    x = other["inward"]
    x[2, 1, 4] += .001
    with pytest.raises(ValueError):
        check.comparison(dry, other, gpu)
    x[3] = dry - ((x[0] + x[1]) + x[2])
    report = check.comparison(dry, other, gpu)
    assert report["inward"]["samples"] == 968
    assert report["inward"]["outside"] == 2
    assert report["released"]["outside"] == 0


def evidence():
    n = 1027
    ident = dict(artist="first", plan_sha256="fixed", frames=n, kind="fixture")
    hashes = {k: native.stereo(split(mixture(n))) for k in native.full.ARMS}
    entry = ident | dict(native_sha256=copy.deepcopy(hashes), input_sha256="aa" * 32,
                         exact_residual=True, repeat_matched=True, seconds=.5,
                         bounds=dict(inward=16, legacy=16),
                         comparison={k: dict(samples=8*n, peak=0., outside=0) for k in native.full.ARMS})
    return ident, entry, dict(fixture="aa" * 32, hashes=hashes)


@pytest.mark.parametrize("field,value", [
    ("artist", "second"), ("kind", "natural"), ("plan_sha256", "other"),
    ("exact_residual", False), ("repeat_matched", False), ("bounds", dict(inward=8, legacy=16)),
    ("input_sha256", "bb" * 32), ("seconds", float("nan")),
])
def test_recovery_rejects_substitution(field, value):
    ident, row, ref = evidence()
    assert check.validate(row, ident, ref) == row
    with pytest.raises((ValueError, ArithmeticError)):
        check.validate(row | {field: value}, ident, ref)


@pytest.mark.parametrize("field,value", [
    ("samples", 8000), ("peak", float("nan")), ("outside", -1), ("outside", 10000),
    ("outside", .5), ("outside", 1),
])
def test_recovery_rejects_invalid_statistics(field, value):
    ident, row, ref = evidence()
    row["comparison"]["original"][field] = value
    with pytest.raises(ValueError):
        check.validate(row, ident, ref)


def test_valid_divergence_is_reported():
    ident, row, ref = evidence()
    row["comparison"]["legacy"].update(peak=.1, outside=35)
    assert check.validate(row, ident, ref)["comparison"]["legacy"]["outside"] == 35
    row["native_sha256"]["inward"]["other"] = "12" * 32
    with pytest.raises(ArithmeticError):
        check.validate(row, ident, ref)


def test_cuda_repeat_order_and_full_record(monkeypatch):
    wave = mixture(512)
    expected = {"hashes": {k: k for k in native.full.ARMS}, "exact_residual": True}
    actor = SimpleNamespace(multi=SimpleNamespace(render_many=lambda waves: [split(x) for x in waves]))
    measure = dict(maximum={k: 0. for k in native.full.ARMS},
                   outside={k: 0 for k in native.full.ARMS}, scalars_per_arm=8 * 512)

    def check_order(tensor, truth, serve, weights, *, native):
        assert np.array_equal(tensor.numpy(), wave)
        for x in study.native.origins.origins(wave):
            assert np.array_equal(serve(x), split(x))
        return expected, measure

    monkeypatch.setattr(native.full, "measure", check_order)
    args = (SimpleNamespace(numpy=lambda: wave), None, {}, None, actor)
    assert check.whole(*args, expected)["raw"]["outside"] == 0
    with pytest.raises(ArithmeticError):
        check.whole(*args, expected | {"exact_residual": False})


def test_study_schedule_has_no_gaps():
    items = study.schedule()
    assert items[:2] == [("commercial", 0), ("external", 0)]
    assert len(set(items)) == len(items) == 117
    for panel, size in (("commercial", 64), ("external", 53)):
        assert [j for name, j in items if name == panel] == list(range(size))
    assert len(check.ALL) == 10
    assert "legacy" not in native.NATIVE


def test_native_queue_defers_missing_recording(tmp_path):
    audit = study.Comparison({}, None, "new", tmp_path, tmp_path, None, None, None)
    audit.poll()
    assert len(audit.queue) == 30 and audit.pending is None
    with pytest.raises(ValueError):
        audit.drain()


def test_inflight_native_does_not_launch_another(tmp_path):
    actor = SimpleNamespace(timed=lambda value: value)
    audit = study.Comparison({}, None, "new", tmp_path, tmp_path, actor, None, None)
    audit.pending = (SimpleNamespace(done=lambda: False),)
    assert audit.timed(2) == 2
    assert len(audit.queue) == 30


def test_registered_stop_precedes_work(tmp_path):
    target = tmp_path / "stop.json"
    target.write_text(json.dumps({"operator": "pause"}))
    audit = study.Comparison({"stop_files": [str(target)]}, None, "new", tmp_path, tmp_path,
                             None, None, None)
    with pytest.raises(SystemExit):
        audit.poll()


@pytest.mark.parametrize("arm,accept", [("legacy", True), ("released", False), ("inward", False)])
def test_end_to_end_ledger_includes_every_sample(tmp_path, monkeypatch, arm, accept):
    """Drive all 30 public record paths, then recheck from disk without new rendering."""
    root, out = tmp_path / "songs", tmp_path / "checks"
    short = {k: 129 for k in native.full.PANELS}
    monkeypatch.setattr(native, "LENGTHS", short)
    p = dict(assessments={}, whole_song_schedule={"sha256": "song"}, reverse_endpoint={"sha256": "gains"},
             serial_references={}, input_bindings={}, host_cpus=[])
    samples = mixture(1027)
    stems = {k: split(samples) for k in native.full.ARMS}
    reference = tmp_path / "whole.json"
    replay = dict(source=native.sha(native.__file__), plan_sha256="control", registered="song",
                  cpu_only=True, optimizer_updates=0, frames=1027, checks=dict(inward=16, legacy=16),
                  input_sha256=native.digest(samples), hashes={k: native.stereo(t) for k,t in stems.items()})
    reference.write_text(json.dumps(replay))
    p.update(objective=dict(whole_reference=str(reference)), replay={"sha256": "control"})
    p["input_bindings"][str(reference)] = native.sha(reference)
    cert = dict(blocks=2, source_inequalities=16, violations=0, changed_blocks=0)
    row = dict(frames=1027, errors={k: [0.] * 4 for k in stems},
               hashes={k: [["13" * 32, "ab" * 32] for _ in range(4)] for k in stems},
               certificate=cert, legacy_certificate=cert, exact_residual=True)
    short_hashes = {k: native.stereo(v[..., :129]) for k, v in stems.items()}
    for d in native.full.PANELS:
        first = dict(artist=d, offsets=[0])
        p["assessments"][d] = dict(songs=[first])
        f = root / d / "000.json"
        f.parent.mkdir(exist_ok=True, parents=True)
        f.write_text(json.dumps(dict(item=first, plan_sha256="song", endpoint_sha256="gains",
                                     device="cuda:0", views={k: row for k in native.full.pilot.KINDS})))
        h = tmp_path / (d + ".json")
        h.write_text(json.dumps(dict(panel=d, source=native.sha(native.__file__), hashes=short_hashes,
                                     cpu_only=True, fit_updates=0, checks=dict(inward=8, legacy=8),
                                     fixture=native.digest(samples[:, :129]))))
        p["serial_references"][d] = str(h)
        p["input_bindings"][str(h)] = native.sha(h)

    def data(*args):
        return {"mixture": check.torch.from_numpy(samples)}

    def physical(values, kind):
        return values["mixture"], []

    def fake_native(dry, path, digest, cpu_set):
        results = {k: split(dry) for k in stems}
        counts = 8 * ((dry.shape[-1] + 1023) // 1024)
        return (results, dict(inward=counts, legacy=counts),
                {k: native.stereo(t) for k, t in results.items()}, .1)

    def fake_compare(wave, truth, outputs, *args):
        stats = {k: dict(peak=0., outside=0, samples=8*1027) for k in outputs}
        stats[arm].update(peak=.01, outside=2)
        return stats

    def short_compare(dry, values, *args):
        return check.comparison(dry, values, values)

    monkeypatch.setattr(native.full, "material", data)
    monkeypatch.setattr(native.full, "physical", physical)
    monkeypatch.setattr(study, "prepare", fake_native)
    monkeypatch.setattr(check, "whole", fake_compare)
    monkeypatch.setattr(check, "fixture", short_compare)
    actor = SimpleNamespace(source=object())
    with study.ThreadPoolExecutor(max_workers=1) as pool:
        runner = study.Comparison(p, None, "result", root, out, actor, None, pool)
        runner.drain()
    # Recovery has neither a worker nor a CUDA renderer.
    study.Comparison(p, None, "result", root, out, None, None, None).drain()
    values = check.summary(p, "result", root, out)
    assert values["views"] == 27 and len(values["files"]) == 30 and values["clips"] == 3
    assert values["within_tolerance"] is accept and values["outside"][arm] == 54
    assert values["clip_samples_per_arm"] == 3*129*8
    assert values["complete_samples_per_arm"] == 27*1027*8
    assert values["complete_bounds_per_guard"] == 27*16
    assert values["clip_bounds_per_guard"] == 3*8
    reference.write_text(json.dumps(replay | {"frames": 1024}))
    with pytest.raises(ArithmeticError):
        check.summary(p, "result", root, out)
    reference.write_text(json.dumps(replay))
    selected = root / "commercial" / "000.json"
    selected.write_text(selected.read_text() + " ")
    with pytest.raises(ValueError):
        check.summary(p, "result", root, out)
