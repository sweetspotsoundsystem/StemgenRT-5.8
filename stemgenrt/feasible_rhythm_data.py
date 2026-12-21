"""Disjoint artist schedules and causal, CUDA-only feature extraction for rhythm guides."""
import hashlib
import random
from collections import defaultdict

import torch
from torch.nn import functional as F

from . import checkpoint, feasible_rhythm as guide, pair_protection, data, rhythm_frozen, rhythm_sum
from .rhythm_measurements import KINDS, ROLES, intervention

CROP_SEED = 2026121202
SEED = 2026121208
SCHEMA = "protected-rhythm-students-v1"
WARM = 88064
SCORED = 65536
LENGTH = WARM + SCORED
COPIES = 4
PASSES = 8
BATCH = 2


def rank(*fields):
    return hashlib.sha256("|".join(map(str, (CROP_SEED, *fields))).encode()).hexdigest()


def schedule(songs, withheld, excluded):
    """Draw four disjoint crops per fit artist, balancing eight identity controls."""
    pool = defaultdict(list)
    for row in songs:
        key = row["id"]
        if row["artist"] in withheld:
            raise ValueError("A held artist reached the fit inventory")
        for i in range(65536, row["frames"]-LENGTH-32768+1, 32768):
            if all(i >= b or i+LENGTH <= a for a, b in excluded.get(key, ())):
                pool[row["artist"]].append((key, i))
    subjects = sorted({t["artist"] for t in songs}, key=lambda a:rank("artist", a))
    result = []
    for j, artist in enumerate(subjects):
        seen = []
        choices = sorted(pool[artist], key=lambda x:rank("fit", *x))
        for song, at in choices:
            if any(prev == song and abs(at-offset) < LENGTH for prev, offset in seen):
                continue
            seen.append((song, at))
            if len(seen) == COPIES:
                break
        if len(seen) < COPIES:
            raise ValueError("Too few available disjoint fitting intervals")
        for k, (song, at) in enumerate(seen):
            guard = KINDS[1+(j+2*k)%8]
            result.append(dict(artist=artist, id=song, offset=at, guard=guard))
    return result


def order(items):
    """Return an explicit deterministic sequence of balanced optimizer batches."""
    counts = defaultdict(int)
    for item in items:
        counts[item["artist"]] += 1
    if not items or len(items) % BATCH or max(counts.values()) > len(items) // 2:
        raise ValueError("Need complete fitting batches from distinct artists")
    rng = random.Random(SEED)
    sequence = []
    for _ in range(PASSES):
        ids = list(range(len(items)))
        for attempt in range(128):
            rng.shuffle(ids)
            if all(items[a]["artist"] != items[b]["artist"] for a,b in zip(ids[::2],ids[1::2])):
                break
        else:
            raise ValueError("Could not generate the registered batch order")
        sequence.extend([ids[i:i+BATCH] for i in range(0, len(ids), BATCH)])
    return sequence


def tracks(plan):
    m = plan["manifest"]
    db = data.load_manifest(m["path"], expected_split="train", expected_sha256=m["sha256"],
                            verify_audio_hashes=False)
    return {x.track_id:x for x in db.tracks}


def parent_models(p, include_joint=False):
    def load(row):
        net = checkpoint.load_model(row["path"], expected_sha256=row["sha256"], role="ema", device="cuda")
        if net.training or any(t.requires_grad or not t.is_cuda for t in net.parameters()):
            raise ValueError("Expected frozen CUDA models")
        return net
    peers = {s:load(p["models"][s]) for s in ROLES[:3]}
    if include_joint:
        peers["joint"] = load(p["joint"])
    return peers


@torch.no_grad()
def features(peers, mix):
    """Prime and flush once. Each memory row is from the frame emitting its physical hop."""
    if not mix.is_cuda or mix.shape[:2] != (1, 2) or mix.ndim != 3 or not mix.size(-1) or mix.size(-1) % guide.HOP:
        raise ValueError("Use one aligned CUDA stereo input")
    source_outputs, final_layers = [], []
    for s, width in zip(ROLES[:3], guide.MEMORY, strict=True):
        m = peers[s]
        if tuple(m.sources) != (s,):
            raise ValueError("Mismatched specialist")
        state = m.render(mix[..., :guide.HOP]).state
        chunks, hidden = [], []
        future = F.pad(mix[..., guide.HOP:], (0, guide.HOP))
        for i, block in enumerate(future.split(rhythm_frozen.BLOCK, dim=-1)):
            batch, mem = m.render(block, state, return_memory=True)
            state = batch.state
            at = i * rhythm_frozen.BLOCK
            if (mem.shape != (1, block.size(-1)//guide.HOP, width)
                    or not torch.equal(batch.delayed_mixture, mix[..., at:at+block.size(-1)])
                    or not torch.equal(mem[:, -1], state.global_hidden[-1])):
                raise ArithmeticError("Changed output time or GRU memory alignment")
            chunks.append(batch.deployed[:, 0])
            hidden.append(mem)
        source_outputs.append(torch.cat(chunks, -1))
        final_layers.append(torch.cat(hidden, 1))
    return rhythm_sum.pack(mix, *source_outputs), torch.cat(final_layers, -1)


def teacher_change(mix, stems, joint):
    """The preregistered first passing protection recipe is the filtered sum."""
    own, other = (s[:,0]+s[:,1] for s in (stems, joint))
    return rhythm_sum.correct(mix, stems, own-other, rhythm_sum.smooth_weights(stems))


def labels(mix, stems, reference, joint):
    """Two supervision sources crossed with projection before learning."""
    guided = teacher_change(mix,stems,joint)
    d,b = (.5*(reference[:,:2]+stems[:,:2])).unbind(1)
    direct = rhythm_sum.pack(mix,d,b,stems[:,2])
    safe = pair_protection.protect(mix.repeat(2,1,1),stems.repeat(2,1,1,1),torch.cat((guided,direct)))
    fixed, oracle = safe.chunk(2,0)
    return {k:v[:,:2]-stems[:,:2] for k,v in zip(guide.ARMS,(guided,direct,fixed,oracle),strict=True)}


@torch.no_grad()
def training_example(peers, media, control, *, targets=labels):
    """Keep the previous hop of predictors and the full preceding filter history at the crop."""
    if control not in KINDS[1:]:
        raise ValueError("Expected a physical control")
    items = []
    for kind in ("natural", control):
        x, refs = intervention(media, kind)
        mix = x[None].cuda()
        if mix.size(-1) != LENGTH:
            raise ValueError("Incomplete input")
        base, memory = features(peers, mix)
        begin = WARM-guide.HOP
        subset = dict(x=guide.features(mix,base,memory)[:,begin//guide.HOP:].contiguous().clone(),
                      basis=guide.carriers(base)[...,begin:].contiguous(), dry=mix[...,WARM:].contiguous())
        if kind=="natural":
            joint = rhythm_frozen.stream_joint(peers["joint"],mix)
            aims = targets(mix,base,refs[None].cuda(),joint)
            subset.update({k:v[...,WARM:].contiguous() for k,v in aims.items()})
        else:
            subset.update({k:torch.zeros_like(base[:,:2,:,WARM:]) for k in aims})
        items.append(subset)
    return {k:torch.cat([m[k] for m in items],dim=0) for k in items[0]}
