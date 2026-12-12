"""Reference-only selection of interrupted and quiet continuations for a GRU diagnostic."""
import hashlib

import torch

from .rhythm_frozen import read_song

SEED = 2026121203
SCHEMA = "paired-recurrent-histories-v1"
HOP = 128
CUT = 90112
CROSSFADE = 1024
COMMON = 4096
SWAP = CUT + COMMON
SKIP = 2 * HOP
ORIGIN = SWAP + SKIP - HOP
WINDOWS = ((0, 4410), (4410, 22050), (22050, 88200))
LENGTH = SWAP + SKIP + 690 * HOP
TARGETS = ("drums", "bass", "vocals")


def ranked(*args):
    return hashlib.sha256("|".join(map(str, (SEED, *args))).encode()).hexdigest()


def addresses(songs, excluded, limit=16):
    """One deterministic song per artist and up to 16 offsets outside prior marked regions."""
    by_artist = {}
    for item in songs:
        k = item["id"]
        starts = [v for v in range(131072, item["frames"] - LENGTH - 65536 + 1, 65536)
                  if all(v >= right or v + LENGTH <= left for left, right in excluded.get(k, ()))]
        choices = sorted(starts, key=lambda s: ranked("cut", k, s))[:limit]
        if choices:
            by_artist.setdefault(item["artist"], []).append(item | {"offsets": choices})
    return [min(by_artist[a], key=lambda v: ranked("song", v["id"])) for a in sorted(by_artist)]


def active(cut, name):
    """Use fixed thresholds before any model output exists. No acoustic predictions."""
    source = cut[name].double()
    bed = cut["mixture"].double() - source
    powers = []
    # A real event before the common continuation, and real music at both future scales.
    for left, right in ((CUT-CROSSFADE-22050, CUT-CROSSFADE), (ORIGIN, ORIGIN+22050),
                        (ORIGIN+22050, ORIGIN+88200)):
        a = source[:, left:right].square().mean().item()
        b = bed[:, left:right].square().mean().item()
        if min(a, b) < 1.e-6 or min(a, b) < .001 * (a+b):
            return None
        powers.append([a, b])
    return powers


def select(p, tracks, item):
    cuts = read_song(p, tracks, item, LENGTH)
    selected = {}
    for name in TARGETS:
        for i, audio in zip(item["offsets"], cuts, strict=True):
            when = active(audio, name)
            if when is not None:
                selected[name] = dict(offset=i, reference_power=when)
                break
    return dict(item=item, selected=selected, model_evaluations=0, optimizer_updates=0)
