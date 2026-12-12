"""Reference-only selection of genuine Vocal endings, fades and matched edits."""
import torch

from . import vocal_gate_data as data, rhythm_frozen
from .recurrent_history_data import CUT, CROSSFADE, ORIGIN

SCHEMA = "natural-vocal-endings-v1"
SEED = 2026121216
SPAN = 22050
NATURAL = ("ending","fade")
LIMITS = dict(min_power=1.e-6, lead_fraction=.01, bed_fraction=.001,
              ending_ratio=.01, ending_bed=.01, fade_low=.0625, fade_high=.25)


def levels(media):
    """Measure only the two half-second stereo reference windows."""
    x,v = media["mixture"], media["vocals"]
    if (x.shape != (2,data.LENGTH) or v.shape != x.shape
            or x.device.type != "cpu" or v.device.type != "cpu"):
        raise ValueError("Enrollment requires complete unprocessed stereo audio")
    powers = []
    for start in (CUT-CROSSFADE-SPAN, ORIGIN):
        clip = slice(start,start+SPAN)
        source = v[...,clip].double()
        bed = x[...,clip].double()-source
        powers.append([source.square().mean().item(),bed.square().mean().item()])
    return powers


def category(powers):
    """A real ending loses at least 20 dB. A softer continuation loses 6 to 12 dB."""
    (v,b),(later,backing) = powers
    p = LIMITS
    if (min(v,b,backing) < p["min_power"] or v < p["lead_fraction"]*(v+b)
            or b < p["bed_fraction"]*(v+b) or backing < p["bed_fraction"]*(later+backing)):
        return None
    if later <= p["ending_ratio"]*v and later <= p["ending_bed"]*backing:
        return "ending"
    if (p["fade_low"]*v <= later <= p["fade_high"]*v and later >= p["min_power"]
            and later >= p["bed_fraction"]*(later+backing)):
        return "fade"
    return None


def select(p, tracks, item):
    """Use the first preassigned position independently for each condition."""
    positions = item["offsets"]
    n = item["frames"]
    if (not positions or len(positions) != len(set(positions)) or len(positions)>1024
            or any(type(i) is not int or i%4096 or i < 0 or i+data.LENGTH > n for i in positions)):
        raise ValueError("Unexpected address list")
    media, = rhythm_frozen.read_song(p,tracks,item | dict(offsets=[0]),n)
    found = dict(event=None, ending=None, fade=None)
    for i,at in enumerate(positions):
        subset = {k:t[...,at:at+data.LENGTH] for k,t in media.items()}
        if not found["event"]:
            active = data.history.active(subset,"vocals")
            if active:
                found["event"] = dict(offset=at,levels=active,rank=i)
        if not found["ending"] or not found["fade"]:
            measurements = levels(subset)
            name = category(measurements)
            if name and not found[name]:
                found[name] = dict(offset=at,levels=measurements,rank=i)
        if all(found.values()):
            break
    return dict(item={k:v for k,v in item.items() if k!="offsets"},
                ordinary=positions[0], searched=i+1, **found)


def jobs(row):
    """Each physical intervention is a separate pass. Unedited cuts use their real reference."""
    tasks = [(kind,row["ordinary"],kind) for kind in data.TESTS]
    if row["event"]:
        tasks.extend((kind,row["event"]["offset"],kind) for kind in data.EVENTS)
    tasks.extend((kind,row[kind]["offset"],"natural") for kind in NATURAL if row[kind])
    return tasks
