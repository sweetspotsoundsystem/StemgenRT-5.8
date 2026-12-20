"""Audio-only enrollment, balanced update order and physical Vocal transitions."""
from collections import Counter
import hashlib
import random

import torch

from . import recurrent_history_data as history
from . import recurrent_history, rhythm_frozen
from .rhythm_measurements import intervention

SEED = 2026121207
SCHEMA = "vocal-memory-gates-v1"
COPIES = 4
PASSES = 8
BATCH = 2
LENGTH = history.LENGTH
TRAIN_FRAMES = 32768
PIVOT = history.CUT - 4096
START = history.ORIGIN
END = START + 88200
TESTS = ("natural", "vocals_solo", "vocals_absent", "other_solo", "other_absent")
EVENTS = ("stop", "quiet")


def rank(*fields):
    return hashlib.sha256("|".join(map(str, (SEED, *fields))).encode()).hexdigest()


def candidates(item, blocked, *, is_fit, limit=24):
    """Make the first held clip independent of the activity screen."""
    key = item["id"]
    options = [v for v in range(0, item["frames"]-LENGTH+1, 4096)
               if all(v + LENGTH <= a or v >= b for a, b in blocked.get(key, ()))]
    options.sort(key=lambda pos: rank("fit" if is_fit else "assess", key, pos))
    # Keep candidate starting points separated, even for long continuous events.
    picks = []
    for pos in options:
        if all(abs(pos-v) >= LENGTH for v in picks):
            picks.append(pos)
        if len(picks) >= limit:
            break
    if len(picks) < (COPIES if is_fit else 1):
        raise ValueError("Insufficient distinct intervals")
    return item | {"offsets": picks}


def select(p, tracks, item, *, is_fit):
    samples = rhythm_frozen.read_song(p, tracks, item, LENGTH)
    hits = []
    misses = []
    for pos, clip in zip(item["offsets"], samples, strict=True):
        levels = history.active(clip, "vocals")
        (hits if levels else misses).append(dict(offset=pos, levels=levels))
    fixed = {k:v for k, v in item.items() if k != "offsets"}
    if is_fit:
        chosen = (hits+misses)[:COPIES]
        if len(chosen) != COPIES:
            raise ValueError("Missing fitting crop")
        return dict(item=fixed, crops=chosen, active=len(hits))
    return dict(item=fixed, ordinary=item["offsets"][0], event=hits[0] if hits else None)


def schedule(rows):
    if not rows or len(set(r["item"]["artist"] for r in rows)) != len(rows):
        raise ValueError("Require exactly one recording per fitting artist")
    result = []
    for j, row in enumerate(sorted(rows, key=lambda r:rank("artist", r["item"]["artist"]))):
        item = row["item"]
        if len(row["crops"]) != COPIES:
            raise ValueError("Incorrect number of fitting clips")
        for i, x in enumerate(row["crops"]):
            result.append(x | dict(id=item["id"], artist=item["artist"], guard=TESTS[1+(i+j)%4]))
    return result


def order(items):
    """Four disjoint clips per artist per epoch, different artists within every pair."""
    counts = Counter(it["artist"] for it in items)
    if len(counts)<2 or any(k != COPIES for k in counts.values()):
        raise ValueError("Unbalanced fitting roster")
    rng = random.Random(SEED)
    sequence = []
    for _ in range(PASSES):
        ids = list(range(len(items)))
        for attempt in range(256):
            rng.shuffle(ids)
            if all(items[a]["artist"] != items[b]["artist"] for a, b in zip(ids[0::2], ids[1::2])):
                break
        else:
            raise ValueError("Cannot generate disjoint update order")
        sequence.extend([ids[i:i+BATCH] for i in range(0,len(ids),BATCH)])
    return sequence


def example(media, kind):
    """Both event types keep the same full-level lead, physical bed and mastering residual."""
    if kind in EVENTS:
        (_, wave), ref = recurrent_history.inputs(media, "vocals", kind)
        return wave[0], ref, media["other"]
    if kind in TESTS:
        wave, refs = intervention(media, kind)
        return wave, refs[2], refs[3]
    raise ValueError("Unregistered Vocal intervention")
