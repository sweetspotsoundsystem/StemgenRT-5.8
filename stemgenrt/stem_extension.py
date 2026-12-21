"""Supervise the earlier half of already bound training clips.

The previous fit warmed its recurrent state for 88,064 samples, then scored
65,536. Start a second fit from that final moving average and supervise
the 65,536 samples immediately before the old boundary. Keep real history,
rebuild the physical transition there and leave evaluation unchanged.
"""
from collections import Counter, defaultdict
import math

import torch

from . import live_visits as visits
from . import mask_competition_data as media


SCHEMA = "supervised-training-prefix-v1"
LENGTH, STOP, TARGET = media.LENGTH, media.WARM, media.SAMPLES
PRE = STOP - TARGET
STEPS = visits.BATCHES * visits.PAGES
COLUMNS = ("exposure_power_first", "exposure_power_second")


def config():
    return dict(source="balance", initialize="final_ema", optimizer_state="fresh",
                training_context=PRE, target_start=PRE, target_stop=STOP, target_size=TARGET,
                previously_scored=[STOP, LENGTH], acquisition=media.HOP,
                replay_origin="bound-final-ema", cut=media.CUT_PHASE,
                fade_samples=TARGET, transition_shift=-TARGET,
                gradient_hops=TARGET//media.HOP + 8, logged=list(COLUMNS))


def coverage(p):
    """Check disjointness by song in original sample coordinates, including repeat visits."""
    if ((PRE, STOP, TARGET, LENGTH, media.HOP) != (22528, 88064, 65536, 153600, 128)
            or (p["warmup_samples"], p["scored_samples"]) != (STOP, TARGET)):
        raise ValueError("Unexpected registered sample geometry")
    tracks = {row["id"]:row for row in p["fit_songs"]}
    forbidden = {row["artist"] for panel in p["held"].values() for row in panel}
    forbidden.update(p["forbidden_artists"])
    starts = defaultdict(set)
    counts = Counter()
    for page in range(visits.PAGES):
        plan, shard = visits.plan_for_page(p, page)
        first = shard * visits.PER_SHARD
        for row in plan["schedule"][first:first+visits.PER_SHARD]:
            key, at = row["id"], row["offset"]
            song = tracks[key]
            if (row["artist"] != song["artist"] or row["artist"] in forbidden
                    or at + LENGTH > song["frames"] - 32768
                    or any(at < hi and at+LENGTH > lo for lo, hi in p["excluded"][key])):
                raise ValueError("Unregistered or held material in the extension")
            counts[row["artist"]] += 1
            starts[key].add(at)
    for times in starts.values():
        ordered = sorted(times)
        if any(a + LENGTH > b for a, b in zip(ordered, ordered[1:])):
            raise ValueError("Different training windows overlap")
    distinct = sum(map(len, starts.values()))
    if (distinct != visits.EXPECTED or len(starts) != visits.SONGS
            or len(counts) != visits.ARTISTS or set(counts.values()) != {64}):
        raise ValueError("Incomplete training prefix coverage")
    return dict(artists=len(counts), songs=len(starts), distinct=distinct,
                distinct_target_samples=distinct*TARGET, appearances=sum(counts.values()))


def address(p, step):
    """Identify both songs and the source of the incoming transition."""
    if type(step) is not int or not 1 <= step <= STEPS:
        raise ValueError("Invalid extension update")
    i, j = p["order"][step-1]
    page = (step-1)//visits.BATCHES
    shard, visit = divmod(page, visits.VISITS)
    rows = p["schedule"]
    if any(type(k) is not int or k//visits.PER_SHARD != shard for k in (i, j)):
        raise ValueError("Expected two entries from the registered page")
    donor, mode = rows[j]["donor"], rows[j]["view"]
    if (type(donor) is not int or donor//visits.PER_SHARD != shard
            or len({i, j, donor}) != 3 or mode not in media.MODES
            or rows[i]["donor"] is not None
            or rows[j]["artist"] in {rows[i]["artist"], rows[donor]["artist"]}):
        raise ValueError("Invalid paired transition")
    offsets = p["visits"]["offsets"][visit]
    starts = [offsets[k]+PRE for k in (i, j, donor)]
    return dict(donor=donor, mode=mode, starts=starts)


def prefix(pair):
    """Read only the two early views. Never take context from the old targets."""
    x, t = pair
    if (x.shape != (2, 2, LENGTH) or t.shape != (2, 4, 2, LENGTH)
            or x.dtype != torch.float32 or t.dtype != x.dtype or t.device != x.device
            or any(v.requires_grad or v.is_inference() for v in pair)):
        raise ValueError("Expected the original two frozen stereo views and four aligned labels")
    return x[..., :STOP], t[..., :STOP]


def rebuild(first, second, incoming, mode):
    """Return ordinary, intervention, ordinary and rebuilt transition views.

    Reuse the established physical trajectory. The placeholder padding
    positions the existing fader at the new boundary and is removed before
    any sample reaches the separator. The already mixed transition has
    its change in the old training region and cannot be cropped verbatim.
    """
    a, b, c = (prefix(pair) for pair in (first, second, incoming))
    if len({a[0].device, b[0].device, c[0].device}) != 1:
        raise ValueError("Mismatched training devices")

    def place(pair):
        return tuple(torch.nn.functional.pad(v[0], (TARGET, 0)) for v in pair)

    change = media.transition(place(b), place(c), mode)
    return tuple(torch.cat((u, v[:1], w[None, ..., TARGET:]), 0)
                 for u, v, w in zip(a, b, change, strict=True))


def check_log(which, powers):
    """The louder source in the newly scored region can differ from its old counterpart."""
    if (type(which) is not int or len(powers) != len(COLUMNS)
            or any(type(v) is not float or not math.isfinite(v) or v < 0. for v in powers)
            or which != int(powers[1] > powers[0])):
        raise ArithmeticError("Inconsistent prefix exposure")
