"""Commercial excerpts keep verified timestamps, layout and sample values."""
import copy
import json
import subprocess

import numpy as np
import pytest
import torch

from stemgenrt import ni_stem_crops as cuts


def fixture():
    roles = cuts.ROLES
    rows = [dict(codec_name="alac", sample_rate="44100", channels=2, sample_fmt="s16p",
                 bits_per_raw_sample="16", time_base="1/44100", duration_ts=500000+i, start_pts=0)
            for i in range(5)]
    counts = {r:t["duration_ts"] for r, t in zip(roles, rows, strict=True)}
    return rows, counts


@pytest.mark.parametrize("key,wrong", [
    ("start_pts", 1), ("time_base", "1/48000"), ("channels", 1), ("duration_ts", 510123),
    ("sample_rate", "44101"), ("codec_name", "aac"), ("bits_per_raw_sample", "32"),
    ("sample_fmt", "s32p")])
@pytest.mark.parametrize("index", range(5))
def test_unknown_timeline(key, wrong, index):
    rows, counts = fixture()
    assert cuts.timeline(rows, counts)
    rows[index][key] = wrong
    assert not cuts.timeline(rows, counts)


@pytest.mark.parametrize("pop", range(5))
def test_must_match_roles(pop):
    rows, counts = fixture()
    assert not cuts.timeline(rows[:pop]+rows[pop+1:], counts)
    del counts[cuts.ROLES[pop]]
    with pytest.raises(ValueError):
        cuts.timeline(rows, counts)


@pytest.mark.parametrize("size", [0, -1, None, True, 0.2])
def test_counts(size):
    rows, counts = fixture()
    counts["mixture"] = size
    with pytest.raises(ValueError):
        cuts.timeline(rows, counts)


def test_mixed_precision_declines():
    rows, counts = fixture()
    for i, row in enumerate(rows):
        row.update(sample_fmt="s32p", bits_per_raw_sample="24")
        assert cuts.timeline(rows, counts) == (i == 4)


@pytest.mark.parametrize("i", [0, 1, 3, 69, 317, 5000, 8191])
@pytest.mark.parametrize("length", [1, 63, 1536])
def test_time_and_channel_layout(i, length, monkeypatch):
    data = np.arange(length*10, dtype=np.float32).reshape(length, 5, 2)
    calls = []
    def request(cmd, **kwargs):
        calls.append(cmd)
        assert cmd[0] == "ffmpeg" and cmd[-1] == "pipe:1" and cmd[cmd.index("-i")+1] == "file with spaces"
        assert cmd[cmd.index("-f")+1] == "f32le" and "pcm_f32le" in cmd
        assert kwargs["check"] and kwargs["capture_output"] and kwargs["timeout"] > 0
        stamp = float(cmd[cmd.index("-ss")+1])
        assert round(stamp*44100) == i*4096
        fields = cmd[cmd.index("-filter_complex")+1]
        assert fields.startswith("".join(f"[0:a:{j}]" for j in range(5))+"amerge=inputs=5,")
        assert fields.endswith(f"atrim=end_sample={length}[audio]")
        return subprocess.CompletedProcess(cmd, 0, data.astype("<f4").tobytes())
    monkeypatch.setattr(cuts.subprocess, "run", request)
    result = cuts.span("file with spaces", i*4096, length)
    assert len(calls) == 1
    assert tuple(result) == ("mixture", "drums", "bass", "other", "vocals")
    for j, role in enumerate(cuts.ROLES):
        x = result[role]
        assert x.dtype == torch.float32 and x.is_contiguous()
        assert x.shape == (2, length)
        np.testing.assert_array_equal(x.numpy(), data[:, j].T)
    result["drums"].zero_()
    np.testing.assert_array_equal(result["bass"].numpy(), data[:, 2].T)


@pytest.mark.parametrize("start", [True, -4096, 5, 4096.0])
def test_bad_start(start):
    with pytest.raises(ValueError):
        cuts.span(None, start, 8)


@pytest.mark.parametrize("bad", [0, -3, True, "8", 0.5])
def test_bad_length(bad):
    with pytest.raises(ValueError):
        cuts.span(None, 0, bad)


@pytest.mark.parametrize("raw", [b"", b"x"*39, b"x"*80, np.ones(10, dtype="<f4").tobytes()+b"0",
                                 np.full(10, float("nan"), dtype="<f4").tobytes()])
def test_bad_waveform(monkeypatch, raw):
    monkeypatch.setattr(cuts.subprocess, "run", lambda *a, **k:subprocess.CompletedProcess([], 0, raw))
    with pytest.raises(ValueError):
        cuts.span("raw", 0, 1)


def material(tmp_path):
    rows, counts = fixture()
    f = tmp_path/"track.stem.mp4"
    f.write_bytes(b"verified")
    return rows, dict(path=str(f), source_sha256=cuts.original.sha(f), offsets=[4096, 8192],
                      frames=min(counts.values()), stream_frames=counts)


@pytest.mark.parametrize("field,bad", [
    ("source_sha256", "0"*64), ("offsets", [-1]), ("frames", 2),
    ("offsets", [4096, True]), ("offsets", []), ("offsets", [499712]), ("offsets", [1.0]),
    ("offsets", None), ("offsets", 0)])
def test_fail_before_decode(tmp_path, monkeypatch, field, bad):
    _, item = material(tmp_path)
    item[field] = bad
    monkeypatch.setattr(cuts, "seek_compatible", lambda *a:True)
    monkeypatch.setattr(cuts, "span", lambda *a:pytest.fail("Unexpected decode"))
    with pytest.raises(ValueError):
        cuts.cuts(item, 4096)


def test_probe(tmp_path, monkeypatch):
    rows, item = material(tmp_path)
    def run(args, **kwargs):
        assert args[0] == "ffprobe" and args[-1] == item["path"]
        assert kwargs["capture_output"] and kwargs["check"]
        data = json.dumps(dict(streams=rows)).encode()
        return subprocess.CompletedProcess(args, 0, data)
    monkeypatch.setattr(cuts.subprocess, "run", run)
    monkeypatch.setattr(cuts, "span", lambda f, t, n:(str(f), t, n))
    before = copy.deepcopy(item)
    assert cuts.cuts(item, 128) == [(item["path"], i, 128) for i in item["offsets"]]
    assert item == before
    item["offsets"] = [8192, 4096, 8192]
    assert cuts.cuts(item, 256) == [(item["path"], i, 256) for i in item["offsets"]]
    rows[0]["start_pts"] = 10
    assert cuts.cuts(item, 128) is None
    rows[0]["start_pts"] = 0
    item["offsets"] = [4]
    assert cuts.cuts(item, 128) is None
