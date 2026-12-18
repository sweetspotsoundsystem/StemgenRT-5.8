"""Read aligned crops from a verified Native Instruments ALAC container.

The five stereo streams keep their original order and levels. Seek in the
compressed input, trim in whole samples and copy each stereo pair separately.
The full decoder is the fallback for unsupported metadata. A training pass
must also verify the resulting clip fingerprints against its control.
"""
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from . import ni_stem_audio as original

RATE = 44100
GRID = 4096
ROLES = original.ROLES


def timeline(streams, counts):
    """Restrict seeking to zero-based, sample-addressed 16 or 24 bit ALAC."""
    if (not isinstance(counts, dict) or set(counts) != set(ROLES)
            or any(type(n) is not int or n <= 0 for n in counts.values())):
        raise ValueError("Five verified positive stream lengths required")
    if not isinstance(streams, list) or len(streams) != len(ROLES):
        return False
    formats = set()
    for role, row in zip(ROLES, streams, strict=True):
        if not isinstance(row, dict):
            return False
        if (row.get("codec_name") != "alac" or str(row.get("sample_rate")) != str(RATE)
                or row.get("channels") != 2 or row.get("start_pts") != 0
                or row.get("time_base") != "1/44100" or row.get("duration_ts") != counts[role]):
            return False
        formats.add((row.get("sample_fmt"), str(row.get("bits_per_raw_sample"))))
    return len(formats) == 1 and formats.issubset({("s16p", "16"), ("s32p", "24")})


def seek_compatible(path, counts):
    fields = "stream=codec_name,sample_rate,channels,start_pts,time_base,duration_ts,sample_fmt,bits_per_raw_sample"
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
                            fields, "-of", "json", str(path)],
                           check=True, capture_output=True, timeout=180)
    return timeline(json.loads(probe.stdout)["streams"], counts)


def span(path, start, length):
    """Use a single FFmpeg process per excerpt, with ten channels in file order."""
    if (type(start) is not int or start < 0 or start % GRID
            or type(length) is not int or length <= 0):
        raise ValueError("Expected an aligned offset and a positive sample count")
    stamp = f"{start/RATE:.9f}"
    sources = "".join(f"[0:a:{i}]" for i in range(len(ROLES)))
    expr = sources + f"amerge=inputs={len(ROLES)},atrim=end_sample={length}[audio]"
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-filter_complex_threads", "1", "-threads", "1",
           "-ss", stamp, "-i", str(path), "-filter_complex", expr, "-map", "[audio]",
           "-f", "f32le", "-c:a", "pcm_f32le", "pipe:1"]
    raw = subprocess.run(cmd, check=True, capture_output=True, timeout=180).stdout
    if len(raw) != length * len(ROLES) * 8:
        raise ValueError("Incomplete multichannel crop")
    values = np.frombuffer(raw, dtype="<f4").reshape(length, len(ROLES), 2)
    arrays = values.transpose(1, 2, 0).copy()
    if not np.isfinite(arrays).all():
        raise ValueError("Nonfinite multichannel crop")
    return {role:torch.from_numpy(arrays[i]) for i, role in enumerate(ROLES)}


def cuts(item, length):
    """Return all requested slices, or None for a full decode using the old reader."""
    path = Path(item["path"])
    if original.sha(path) != item["source_sha256"]:
        raise ValueError("Changed commercial stem container")
    counts = item["stream_frames"]
    if not seek_compatible(path, counts):
        return None
    if type(item["frames"]) is not int or min(counts.values()) != item["frames"]:
        raise ValueError("Incorrect common length")
    offsets = item["offsets"]
    if (type(length) is not int or length <= 0 or not isinstance(offsets, (tuple, list)) or not offsets
            or any(type(i) is not int or i < 0 or i + length > item["frames"] for i in offsets)):
        raise ValueError("Incomplete crop addresses")
    if any(i % GRID for i in offsets):
        return None
    return [span(path, i, length) for i in offsets]
