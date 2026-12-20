"""Authenticate and assemble evaluation-only studio passages from original FLAC members."""
import hashlib
import io
from pathlib import Path
import time
import zlib

import numpy as np
import soundfile as sf
import torch

from . import stem_swap as swap, sustain_match as match

ROLES = ("kick", "overhead", "bass", "back")
LEVELS = {"kick": .065, "overhead": .065, "bass": .10, "back": .08}


def fetch_member(source, revision, archives, member):
    import requests

    archive = member["archive"]
    url = source + "/resolve/" + revision + "/" + archive
    packed = bytearray()
    length = member["compressed"]
    base = member["data_offset"]
    with requests.Session() as session:
        for relative in range(0, length, 6_000_000):
            count = min(length - relative, 6_000_000)
            lo = base + relative; hi = lo + count - 1
            expected = f"bytes {lo}-{hi}/{archives[archive]['size']}"
            for attempt in range(5):
                try:
                    with session.get(url, params={"range_start": lo, "range_end": hi},
                                     headers={"Range": f"bytes={lo}-{hi}", "Accept-Encoding": "identity"},
                                     stream=True, timeout=(12, 50)) as response:
                        response.raise_for_status()
                        if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                            raise IOError("Incorrect range in immutable studio archive")
                        part = response.raw.read(count + 1)
                        if len(part) != count:
                            raise IOError("Incomplete studio archive member range")
                    packed.extend(part)
                    break
                except (requests.RequestException, OSError):
                    if attempt == 4:
                        raise
                    time.sleep(2 ** (attempt + 1))
    if member["method"] == 8:
        buf = zlib.decompress(packed, -15)
    elif member["method"] == 0:
        buf = bytes(packed)
    else:
        raise ValueError("Unsupported ZIP member compression")
    if len(buf) != member["size"] or (zlib.crc32(buf) & 0xffffffff) != member["crc32"]:
        raise ValueError("Original FLAC length or archive CRC changed")
    return buf


def pcm_digest(left_aligned, bits):
    if bits not in (16, 24):
        raise ValueError("Expected signed 16- or 24-bit FLAC")
    md5 = hashlib.md5()
    for at in range(0, len(left_aligned), 131072):
        block = left_aligned[at:at+131072]
        right = np.ascontiguousarray(block >> (32-bits), dtype="<i4")
        packed = right.view("u1").reshape(*right.shape, 4)[..., :bits//8]
        md5.update(packed.tobytes())
    return md5.hexdigest()


def decode(buf, member):
    from scipy.signal import resample_poly

    with sf.SoundFile(io.BytesIO(buf)) as h:
        if (h.format != "FLAC" or h.subtype != f"PCM_{member['bits']}" or
                (len(h), h.samplerate, h.channels) != (member["frames"], member["rate"], member["channels"])):
            raise ValueError("FLAC geometry or sample format changed")
        native = h.read(dtype="int32", always_2d=True)
    if pcm_digest(native, member["bits"]) != member["pcm_md5"]:
        raise ValueError("Decoded PCM does not match the original FLAC signature")
    audio = np.ascontiguousarray(native.T, dtype=np.float32) * np.float32(1./2**31)
    if member["rate"] == 48000:
        audio = resample_poly(audio, 147, 160, axis=-1, window=("kaiser", 5.), padtype="constant")
    elif member["rate"] != 44100:
        raise ValueError("Unsupported study sample rate")
    return np.ascontiguousarray(audio, dtype=np.float32)


def passages(components, warm, scored):
    n = min(x.shape[-1] for x in components.values())
    gains = {}
    for role in ROLES:
        x = components[role][..., :n]
        power = np.einsum("ij,ij->", x, x, dtype=np.float64) / x.size
        gains[role] = float(min(8., LEVELS[role] / max(1e-8, np.sqrt(power))))
    def stereo(role, lo, hi):
        x = components[role][:, lo:hi] * np.float32(gains[role])
        return x if x.shape[0] == 2 else np.broadcast_to(x, (2, hi-lo))
    length = warm + scored
    bounds = np.linspace(0, n//swap.HOP, 9, dtype=int) * swap.HOP
    clips, points = [], []
    for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
        slack = (hi-lo-length)//swap.HOP
        if slack < 0:
            raise ValueError("Native recording cannot provide eight disjoint passages")
        candidates = sorted({int(lo+swap.HOP*(slack*q//4)) for q in (1, 2, 3)})
        choices = []
        for at in candidates:
            left, right = at+warm+swap.START, at+length
            drum = stereo("kick", left, right) + stereo("overhead", left, right)
            bass = stereo("bass", left, right)
            active = [np.square(w, dtype=np.float64).reshape(2,-1,swap.HOP).mean(axis=(0,2)) >= .004**2
                      for w in (drum, bass)]
            choices.append((int((active[0] & active[1]).sum()), -at))
        activity, neg = max(choices); at = -neg
        dr = stereo("kick", at, at+length) + stereo("overhead", at, at+length)
        ba = np.array(stereo("bass", at, at+length), copy=True)
        mix = (dr + ba) + stereo("back", at, at+length)
        clips.append({"mixture": torch.from_numpy(mix), "drums": torch.from_numpy(dr), "bass": torch.from_numpy(ba)})
        points.append(dict(offset=at, joint_active_hops=activity))
    return clips, points, gains


def prepare(plan, item):
    waves, signatures = {}, {}
    for role in ROLES:
        member = item["components"][role]
        buf = fetch_member(plan["external_source"], plan["revision"], plan["archives"], member)
        signatures[role] = hashlib.sha256(buf).hexdigest()
        waves[role] = decode(buf, member)
    clips, points, gains = passages(waves, plan["warmup_samples"], plan["scored_samples"])
    del waves
    pairs, eligible = match.screen(clips, plan["warmup_samples"])
    selected = {j: clips[j] for pair in pairs for j in pair["indices"]}
    fingerprints = {str(j): {stem: hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()
                             for stem,t in v.items()} for j,v in selected.items()}
    return dict(song=item["song"], artist=item["artist"], raw_sha256=signatures, gains=gains, passages=points,
                eligible_pairs=eligible, pairs=pairs, crop_sha256=fingerprints), selected
