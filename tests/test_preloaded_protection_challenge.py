"""Check the transport, registration, measurements and recovery for native playback."""
from copy import deepcopy
import hashlib
import io
import json

import numpy as np
import pytest

from stemgenrt import preloaded_protection_challenge as playback


def record(size, root):
    result = {}
    for name, block in playback.ARM_BLOCK.items():
        count = size // block
        result[name] = dict(blocks=count, changed_blocks=count//2, violations=0, source_inequalities=count*8)
    return dict(frames=playback.WIDTH, dry_sha256="b"*64, mix_energy=12., target_energy=[1.,2.,3.,4.],
                arms={a:dict(hash=hashlib.sha256((root+a).encode()).hexdigest(), errors=[1.]*4)
                      for a in playback.original.ARMS}, certificates=result)


def example():
    a = record(playback.original.SIZE, "host")
    b = record(playback.WIDTH, "gpu")
    key = playback.KEYS[0]
    p = {"native_files": {key: {"sha256": "0"*64}}}
    expected = playback.identity(p, "a"*64, key)
    compare = {name:dict(samples=playback.SAMPLES, outside=0, maximum=3e-6) for name in playback.original.ARMS}
    return a, expected, expected | dict(cuda=b, compare=compare)


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(playback, "SHAPE", (4, 2, 67))
    monkeypatch.setattr(playback, "SIZE", 4*2*67*4)
    rng = np.random.default_rng(619)
    raw = rng.normal(size=(4, 4, 2, 139)).astype(np.float32)
    ref = record(playback.original.SIZE, "before")
    view = {}
    for k, arr in zip(playback.original.ARMS, raw, strict=True):
        view[k] = arr[..., 7:74]
        ref["arms"][k]["hash"] = playback.original.waveform_hash(view[k])
    return ref, view


def test_wire_format_covers_only_strided_centres_and_preserves_channel_order(small):
    ref, view = small
    assert not view["raw"].flags.c_contiguous
    payload = playback.pack(view, ref)
    f = io.BytesIO(b"".join(payload) + b"next")
    out = playback.receive(f, ref)
    assert f.read() == b"next"
    for name, x in view.items():
        assert out[name].dtype == np.float32 and not out[name].flags.writeable
        np.testing.assert_array_equal(out[name], x)


@pytest.mark.parametrize("fault", ["missing","wrong_type","bad_shape","changed","nan"])
def test_never_store_damaged_waveforms(small, fault):
    ref, view = small
    x = view["long"]
    if fault == "missing":
        del view["long"]
    elif fault == "wrong_type":
        view["long"] = x.astype(np.float64)
    elif fault == "bad_shape":
        view["long"] = x[..., :-1]
    elif fault == "changed":
        x[-1, 1, -1] += .3
    elif fault == "nan":
        x[0, 1, 2] = np.nan
        ref["arms"]["long"]["hash"] = playback.original.waveform_hash(x)
    with pytest.raises((ValueError,ArithmeticError)):
        playback.pack(view, ref)


@pytest.mark.parametrize("fault", ["truncated","permuted","corrupt","nonfinite"])
def test_untrusted_pipe_must_reproduce_archive(small, fault):
    ref, view = small
    parts = list(playback.pack(view, ref))
    if fault == "truncated":
        parts[-1] = parts[-1][:-1]
    elif fault == "permuted":
        parts[0], parts[2] = parts[2], parts[0]
    elif fault == "corrupt":
        parts[-1] = parts[-1][:-1] + bytes((parts[-1][-1] ^ 1,))
    elif fault == "nonfinite":
        parts[0] = np.full(playback.SHAPE, np.inf, dtype="<f4").tobytes()
        ref["arms"]["released"]["hash"] = hashlib.sha256(parts[0]).hexdigest()
    with pytest.raises((EOFError, ArithmeticError)):
        playback.receive(io.BytesIO(b"".join(parts)), ref)


def test_exact_challenge_includes_all_physical_inputs_and_counts_every_sample():
    assert playback.KINDS == ("natural", "drums_solo", "drums_absent", "bass_solo", "bass_absent",
                              "vocals_solo", "vocals_absent", "other_solo", "other_absent")
    assert playback.WIDTH == 131072 and playback.original.SIZE == 3*playback.WIDTH
    assert len(set(playback.KEYS)) == len(playback.KEYS) == 81
    assert len(playback.KEYS) * playback.SAMPLES == 84934656
    assert playback.SIZE * 4 * 81 == 1358954496


@pytest.mark.parametrize("field", ["plan_sha256","key","device","native_reference_sha256",
                                    "native_replayed","optimizer_updates","exact_residual"])
def test_recovery_requires_same_identity_and_complete_output(field):
    ref, expected, item = example()
    assert playback.validate_result(item, expected, ref) is item
    item[field] = None
    with pytest.raises(ValueError, match="recovered"):
        playback.validate_result(item, expected, ref)


@pytest.mark.parametrize("where", ["native","cuda"])
@pytest.mark.parametrize("arm", ["short","long"])
@pytest.mark.parametrize("field", ["blocks","changed_blocks","violations","source_inequalities"])
def test_both_lengths_and_all_source_certificates_are_verified(where, arm, field):
    ref, expected, item = example()
    value = ref if where == "native" else item["cuda"]
    value["certificates"][arm][field] = -1
    with pytest.raises(ValueError, match="certificate"):
        playback.validate_result(item, expected, ref)


@pytest.mark.parametrize(("field", "value"), [("samples", 144), ("outside", -1), ("outside", True),
                                               ("outside", playback.SAMPLES+1), ("maximum", float("nan")),
                                               ("maximum", -1.), ("outside", 1)])
def test_reject_impossible_tolerance_receipts(field, value):
    ref, expected, item = example()
    item["compare"]["short"][field] = value
    with pytest.raises(ValueError, match="sample comparison"):
        playback.validate_result(item, expected, ref)


@pytest.mark.parametrize("fault", ["target","dry","mix","missing","negative","infinite","hash"])
def test_score_evidence_is_required(fault):
    ref, expected, item = example()
    result = item["cuda"]
    if fault == "target":
        result["target_energy"][1] += .1
    elif fault == "dry":
        result["dry_sha256"] = "c"*64
    elif fault == "mix":
        result["mix_energy"] = 4.
    elif fault == "missing":
        del result["arms"]["raw"]
    elif fault == "hash":
        result["arms"]["long"]["hash"] = "ab"
    else:
        result["arms"]["short"]["errors"][3] = -2. if fault == "negative" else float("inf")
    with pytest.raises(ValueError):
        playback.validate_result(item, expected, ref)


def test_no_cuda_no_comparison(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "registered")
    monkeypatch.setattr(playback.torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="unavailable"):
        playback.cuda_ready({"gpu_uuid":"registered"}, {})


def test_do_not_load_native_runtime_with_gpu_visible(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "registered")
    with pytest.raises(RuntimeError, match="CPU ONNX"):
        next(playback.native({}, {}, {}, "studio"))


@pytest.mark.parametrize("mismatch", [False, True])
def test_failing_waveform_comparison_remains_reportable(tmp_path, mismatch):
    ref, _, item = example()
    plan = dict(native_files={}, input_bindings={}, numerical_plan={"sha256":"d"*64})
    held = {g:[{"artist":g+str(i), "challenge_offset":i*16384} for i in range(3)]
            for g in playback.original.GROUPS}
    files = {}
    for index, key in enumerate(playback.KEYS):
        group, j, name = key.split("/")
        address = held[group][int(j)]
        native = dict(plan_sha256="d"*64, group=group, kind=name[:-5], mode="native",
                      artist=address["artist"], offset=address["challenge_offset"], native=ref)
        archive = tmp_path / "host" / key
        archive.parent.mkdir(exist_ok=True, parents=True)
        archive.write_text(json.dumps(native))
        h = playback.sha(archive)
        plan["native_files"][key] = dict(path=str(archive), sha256=h)
        plan["input_bindings"][str(archive)] = h
        row = deepcopy(item) | playback.identity(plan, "a"*64, key)
        if mismatch and index == 80:
            row["compare"]["long"].update(outside=2, maximum=.002)
        path = tmp_path / key
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(row))
        files[key] = playback.sha(path)
    data = playback.report(plan, "a"*64, held, tmp_path, files)
    assert data["within_tolerance"] == (not mismatch)
    assert not data["deployment_qualified"] and data["physical_inputs"] == 81
    assert data["comparison"]["long"]["samples"] == 84934656
    assert data["comparison"]["long"]["outside"] == 2*int(mismatch)
    with pytest.raises(ValueError, match="order"):
        playback.report(plan, "a"*64, held, tmp_path, dict(reversed(files.items())))
    path.write_text("{}")
    with pytest.raises(ArithmeticError, match="stored"):
        playback.report(plan, "a"*64, held, tmp_path, files)


def test_validate_never_runs_on_unbound_plan(tmp_path):
    f = tmp_path/"schedule"
    f.write_text("{}")
    with pytest.raises(ValueError, match="Changed replay"):
        playback.validate(f, "f"*64)


@pytest.mark.parametrize("absent", range(4))
def test_exclude_an_inaudible_target_from_the_recording_mean(absent):
    m = record(playback.WIDTH, "example")
    m["target_energy"][absent] = 1e-6*m["mix_energy"]
    assert playback.check_change(m, "natural") == {}


def test_sign_of_the_registered_difference_is_smaller_error_positive():
    m = record(playback.WIDTH, "example")
    m["arms"]["long"]["errors"] = [.5]*4
    effects = playback.check_change(m, "natural")
    assert effects["short_vs_released"] == 0.
    assert effects["long_vs_short"] == pytest.approx(3.0103, abs=1e-5)


@pytest.mark.parametrize("kind", playback.KINDS[1:])
@pytest.mark.parametrize("arm", ["long", "short"])
def test_check_every_reconstructed_source_on_solos_and_mutes(kind, arm):
    m = record(playback.WIDTH, "example")
    idx = ("drums","bass","vocals","other").index(kind.split("_")[0])
    assert playback.check_change(m, kind) == {}
    m["arms"][arm]["errors"][idx] += .001
    with pytest.raises(ArithmeticError, match="increased"):
        playback.check_change(m, kind)
