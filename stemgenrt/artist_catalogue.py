"""Qualify additional commercial training recordings without consulting a separator.

The caller supplies private metadata and a registry covering earlier data splits.
This stage uses neither evaluation metrics nor any model predictions.
"""
from collections import Counter
import hashlib
from pathlib import Path
import re

import torch

from . import live_visits, ni_stem_audio as stems, ni_stem_crops as crops
from . import prospective_commercial_artists as index
from .peer_readout_training import sha


def identity(row):
    tags = row["metadata"]
    names = {index.artist_key(row["artist_key"]), index.artist_key(tags["artist"])}
    for field in ("artist", "tag_artist"):
        value = tags.get(field) or ""
        names.add(index.artist_key(value))
        pieces = re.split(
            r"\s+(?:aka|a\.k\.a\.|feat(?:uring)?\.?|ft\.?|with|vs\.?|presents?|pres\.?)\s+|\s*[&,;/+]\s*",
            value, flags=re.I)
        names.update(index.artist_key(x) for x in pieces)
        # An ASCII alias can occur in older inventories alongside the Unicode spelling.
        import unicodedata
        names.update(index.artist_key(unicodedata.normalize("NFKD", x).encode("ascii", "ignore").decode())
                     for x in pieces)
    names.discard("")
    return names, index.key(tags["title"]), (tags.get("isrc") or "").strip().upper()


def reserve(used, row):
    names, title, isrc = identity(row)
    used["ids"].add(row["uid"])
    used["artists"].update(names)
    used["titles"].add(title)
    if isrc:
        used["isrcs"].add(isrc)


def exclusion(row, used):
    names, title, isrc = identity(row)
    if not names or not title or not index.artist_key(row["artist_key"]):
        return "missing identity"
    if row["uid"] in used["ids"] or title in used["titles"] or (isrc and isrc in used["isrcs"]):
        return "known track"
    if names & used["artists"]:
        return "artist"
    if any(index.related(n, old) for n in names for old in used["artists"]):
        return "related"
    return None


def rank(rows):
    """Take the highest vocal occupancy outside the earlier vocal-heavy shortlist."""
    def priority(uid):
        tie = hashlib.sha256(("artist-breadth-v1 " + uid).encode()).digest()
        return -rows[uid]["activity"]["-30dB"], tie
    return sorted(rows, key=priority)


def locations(uid, frames):
    """Select sixteen disjoint intervals without using the reference content."""
    slots = live_visits.legal(frames, [])
    return sorted(slots, key=lambda t: live_visits.rank("artist-breadth-v1", uid, t))[:16]


def digest(clip):
    hasher = hashlib.sha256()
    for role in stems.ROLES:
        x = clip[role]
        if (x.device.type != "cpu" or x.dtype != torch.float32 or x.shape != (2, live_visits.LENGTH)
                or not torch.isfinite(x).all()):
            raise ValueError("Expected a complete stereo training cut")
        hasher.update(x.contiguous().numpy().astype("<f4", copy=False).tobytes())
    return hasher.hexdigest()


def verify_audio(row, used):
    """Check all streams once and pin every prospective cut against a full decode."""
    if exclusion(row, used) or row["probe_problems"] or row["duration_seconds"] < 120:
        raise ValueError("Unapproved source or reserved identity")
    if not .15 <= row["activity"]["-30dB"] < .50:
        raise ValueError("Outside the registered activity range")
    source = Path(row["source_path"])
    if source.resolve(strict=True) != source or source.stat().st_size != row["source_size"]:
        raise ValueError("Changed source")
    checksum = sha(source)
    fingerprint = index.fingerprint(source)
    if checksum in used["hashes"] or fingerprint in used["fingerprints"]:
        return {"rejected":"duplicate audio"}
    wave, frames = stems.decode(source, checksum)
    count = min(frames.values())
    if count < 120*44100 or max(frames.values())-count > 4096:
        return {"rejected":"duration or timeline"}
    energy = Counter()
    for key, channel in wave.items():
        for part in channel.split(262144, dim=-1):
            if not torch.isfinite(part).all():
                return {"rejected":"nonfinite stream"}
            energy[key] += part.double().square().sum().item()
    if not all(energy[k] > 0 for k in stems.ROLES):
        return {"rejected":"empty stream"}
    uid = row["uid"]
    at = locations(uid, count)
    if len(at) != 16:
        raise ValueError("Insufficient disjoint excerpts")
    expected = {str(i):digest({k:t[:, i:i+live_visits.LENGTH] for k,t in wave.items()}) for i in at}
    if crops.seek_compatible(source, frames):
        for offset in (at[0], at[-1]):
            if digest(crops.span(source, offset, live_visits.LENGTH)) != expected[str(offset)]:
                raise ArithmeticError("Seeked and decoded samples differ")
    fraction = index.reference_vocal_fraction(wave["vocals"], wave["mixture"])
    song = dict(id=uid, root="commercial_training", artist=index.artist_key(row["artist_key"]),
                title=identity(row)[1], path=str(source), frames=count, stream_frames=frames,
                source_sha256=checksum, mixture_fingerprint=fingerprint, reference_vocal_fraction=fraction)
    return dict(song=song, cuts=expected)
