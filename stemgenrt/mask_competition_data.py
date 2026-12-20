"""Fresh artist-balanced cuts with physical deck blends and missing-source controls."""
from collections import Counter,defaultdict
import hashlib
from itertools import zip_longest
import random

import torch

from . import mask_competition as model, rhythm_frozen
from . import specialist_exchange_data as base, specialist_exchange_stream as stream
from .peer_readout_training import allowed, read, sha
from .rhythm_measurements import KINDS, intervention

WARM, SAMPLES, LENGTH = base.WARM, base.SAMPLES, base.LENGTH
HOP, DEVICE = model.HOP, base.DEVICE
SHARDS, PASSES, ARTISTS = 4, 4, 70
PER_SHARD = 4*ARTISTS
BATCHES = PER_SHARD//2*PASSES
SEED = 2026121407
MODES = ("fade","cut")
CUT_PHASE = 63
RELEASE = base.RELEASE
require_cuda = base.require_cuda
verify_parents = base.verify_parents
load_peers = base.load_peers


def rank(*args):
    return hashlib.sha256(repr((SEED,*args)).encode("utf-8")).digest()


def inventory(original):
    """Drop the full previously used intervals, including their warm-up samples."""
    reserved = defaultdict(list)
    for key,ranges in original["excluded"].items():
        reserved[key].extend(ranges)
    for previous in original["schedule"]:
        at = previous["offset"]
        reserved[previous["id"]].append((at,at+LENGTH))
    pool = defaultdict(list)
    for row in original["fit_songs"]:
        artist,key = row["artist"],row["id"]
        if artist in original["forbidden_artists"]:
            raise ValueError("An evaluation artist reached the training inventory")
        slots = []
        after = 0
        for at in range(65536,row["frames"]-LENGTH-32768+1,4096):
            if at>=after and all(at>=b or at+LENGTH<=a for a,b in reserved[key]):
                slots.append((key,at))
                after = at+LENGTH
        if slots:
            pool[artist].append(sorted(slots,key=lambda v:rank("slot",*v)))
    if len(pool)!=ARTISTS:
        raise ValueError("Incomplete training pool")
    # Visit as many different recordings as possible before repeating any recording.
    result = {}
    for artist,choices in pool.items():
        order = sorted(choices,key=lambda v:rank("song",v[0][0]))
        selected = [v for row in zip_longest(*order) for v in row if v is not None][:4*SHARDS]
        if len(selected)!=4*SHARDS:
            raise ValueError("Not enough unused, disjoint excerpts")
        result[artist] = selected
    return result


def schedule(original):
    slots = inventory(original)
    artists = sorted(slots,key=lambda x:rank("artist",x))
    result = []
    for shard in range(SHARDS):
        start = len(result)
        for j,artist in enumerate(artists):
            for position in range(4):
                song,offset = slots[artist][4*shard+position]
                if position%2==0:
                    mode = KINDS[1+(j+2*shard+position//2)%8]
                    donor = None
                else:
                    mode = MODES[(j+position//2+shard)%2]
                    # Each partner contributes a fresh passage within the same shard.
                    peer = (j+1+shard*7+11*(position//2))%ARTISTS
                    donor = start+4*peer+position-1
                result.append(dict(id=song,artist=artist,offset=offset,view=mode,donor=donor))
    if (Counter(r["view"] for r in result)!={**{v:ARTISTS for v in KINDS[1:]},
            "fade":SHARDS*ARTISTS,"cut":SHARDS*ARTISTS}):
        raise ArithmeticError("Unbalanced training views")
    return result


def order(items):
    if len(items)!=SHARDS*PER_SHARD:
        raise ValueError("Incomplete schedule")
    batches = []
    rng = random.Random(SEED)
    for shard in range(SHARDS):
        group = range(shard*PER_SHARD,(shard+1)*PER_SHARD)
        clean = [j for j in group if items[j]["donor"] is None]
        mixed = [j for j in group if items[j]["donor"] is not None]
        if len(clean)!=len(mixed):
            raise ValueError("Balance the two physical controls")
        for _ in range(PASSES):
            rng.shuffle(clean)
            for _ in range(512):
                rng.shuffle(mixed)
                if all(len({items[a]["artist"],items[b]["artist"],items[items[b]["donor"]]["artist"]})==3
                       for a,b in zip(clean,mixed,strict=True)):
                    break
            else:
                raise ValueError("Could not draw three different artists per update")
            batches.extend([i,j] for i,j in zip(clean,mixed,strict=True))
    return batches


def pairs(held):
    """Match artists within strata once, with no shared artists across evaluation pairs."""
    result = {}
    for panel,rows in held.items():
        groups = defaultdict(list)
        for i,r in enumerate(rows):
            groups[r["root"]].append(i)
        if len(groups)!=2 or any(len(v)%2 for v in groups.values()):
            raise ValueError("Each evaluation group needs complete pairs")
        result[panel] = []
        for name,ids in groups.items():
            indices = sorted(ids,key=lambda i:rank("pair",rows[i]["artist"]))
            for a,b in zip(indices[::2],indices[1::2],strict=True):
                if base.key(rows[a]["artist"])==base.key(rows[b]["artist"]):
                    raise ValueError("Same artist on both decks")
                result[panel].append(dict(root=name,artists=[a,b]))
        if len({base.key(r["artist"]) for r in rows})!=len(rows):
            raise ValueError("An artist occurs in more than one pair")
    return result


def catalogue(plan):
    ids = {x["id"] for x in plan["schedule"]}
    selected = [x for x in plan["fit_songs"] if x["id"] in ids]
    held = [x for panel in base.PANELS for x in plan["held"][panel]]
    if len(ids)!=len(selected) or base.disjoint(selected,held)!=(ARTISTS,104):
        raise ValueError("Artist sets changed")
    tracks = base.corpus.tracks(plan)
    a,b = base.inputs(selected,tracks),base.inputs(held,tracks)
    if (len(set(a.values()))!=len(a) or len(set(b.values()))!=len(b) or set(a)&set(b)
            or set(a.values())&set(b.values())):
        raise ValueError("Source content overlap")
    return a|b


def protocol(original):
    items = schedule(original)
    return {k:original[k] for k in base.CORE if k not in ("schedule","order")}|dict(
            schedule=items,order=order(items),pairs=pairs(original["held"]))


def validate(p):
    ref = p["schedule_source"]
    if (sha(ref["path"])!=ref["sha256"] or p["input_bindings"].get(ref["path"])!=ref["sha256"]
            or p["parent_hashes"]!=RELEASE):
        raise ValueError("Unbound reference plan or changed parents")
    original = read(ref["path"])
    base.validate(original)
    if any(p[k]!=v for k,v in protocol(original).items()):
        raise ValueError("Dataset, remixes or optimizer ordering changed")
    files = catalogue(p)
    for r in (*p["models"].values(),p["manifest"]):
        files[r["path"]] = r["sha256"]
    if any(p["input_bindings"].get(k)!=v for k,v in files.items()):
        raise ValueError("Unbound audio or parent checkpoint")
    allowed(p)


def transition(a,b,mode):
    """The dry mixture and its four stems share one physical fader trajectory."""
    if mode not in MODES or len(a)!=2 or len(b)!=2:
        raise ValueError("Expected two decks and a registered transition")
    device = a[0].device
    if any(x.shape!=shape or x.dtype!=torch.float32 or x.requires_grad or x.device!=device
           for deck in (a,b) for x,shape in zip(deck,((2,LENGTH),(4,2,LENGTH)),strict=True)):
        raise ValueError("Misaligned deck audio")
    t = torch.arange(LENGTH,device=device,dtype=torch.int64)-WARM
    if mode=="cut":
        return tuple(torch.where(t<CUT_PHASE,x,y) for x,y in zip(a,b,strict=True))
    phase = t.clamp(0,SAMPLES-1).float()/(SAMPLES-1)
    u = torch.cos(phase*(torch.pi/2)).masked_fill(t>=SAMPLES-1,0.)
    v = torch.sin(phase*(torch.pi/2)).masked_fill(t<=0,0.)
    return tuple(x*u+y*v for x,y in zip(a,b,strict=True))


def _cache(peers,dry,refs,start,guard):
    """Use the original analysis, then keep one preceding synthesis frame per cut."""
    rows = base._capture(peers,dry,refs,start,guard)
    spectrum,wave,dry,truth = rows[3:]
    n = spectrum.size(2)
    features = tuple(v[:,-n:] for v in rows[:3])
    masks = model.vectors(model.decode(peers,features))
    return tuple(v.contiguous() for v in (*masks,spectrum,wave,dry,truth))


def check(rows,batch,*,expected=2):
    steps = SAMPLES//HOP+1
    shapes = [(batch,steps,513,4)]*3+[(batch,2,steps,513),(batch,2,SAMPLES+HOP),
                                     (batch,2,SAMPLES),(batch,4,2,SAMPLES)]
    if (batch!=expected or len(rows)!=7 or any(v.device!=DEVICE or v.shape!=shape or v.requires_grad
            or v.is_inference() or not v.is_contiguous() or not torch.isfinite(v).all()
            or v.dtype!=(torch.complex64 if i==3 else torch.float32)
            for i,(v,shape) in enumerate(zip(rows,shapes,strict=True)))):
        raise ArithmeticError("Incomplete or invalid CUDA mask cache")


@torch.no_grad()
def capture(p,peers,dry,refs):
    require_cuda(p)
    if (torch.is_inference_mode_enabled() or dry.device!=DEVICE or refs.device!=DEVICE
            or dry.shape!=(2,2,LENGTH) or refs.shape!=(2,4,2,LENGTH)):
        raise ValueError("Expected a pair of full CUDA examples")
    rows = _cache(peers,dry,refs,WARM,lambda:require_cuda(p))
    check(rows,dry.size(0))
    return rows


def predict(peers,rows,adapter=None,cues=None):
    masks,spectrum,wave,dry = rows[:3],rows[3],rows[4],rows[5]
    if adapter is not None:
        masks = adapter(masks,model.stereo(spectrum) if cues is None else cues)
    zeros = dry.new_zeros((dry.size(0),1,2,HOP))
    out,_ = stream.synthesize(peers,model.tensors(masks),spectrum,wave,(zeros,)*3)
    return stream.combine(dry,[v[...,HOP:] for v in out])


def prepare(p,peers,shard,*,capture_fn=capture,expand=None,reader=None):
    require_cuda(p)
    if type(shard) is not int or not 0<=shard<SHARDS:
        raise ValueError("Unexpected shard")
    ids = range(shard*PER_SHARD,(shard+1)*PER_SHARD)
    songs = {r["id"]:r for r in p["fit_songs"]}
    tracks = base.corpus.tracks(p)
    if reader is None:
        reader = rhythm_frozen.read_song
    groups,media = defaultdict(list),{}
    for i in ids:
        groups[p["schedule"][i]["id"]].append(i)
    for key,indices in groups.items():
        require_cuda(p)
        row = songs[key]|dict(offsets=[p["schedule"][i]["offset"] for i in indices])
        cuts = reader(p,tracks,row,LENGTH)
        for i,cut in zip(indices,cuts,strict=True):
            if row["artist"]!=p["schedule"][i]["artist"]:
                raise ValueError("Incorrect excerpt address")
            media[i] = cut
    cache,receipts = {},[]
    for i in ids:
        require_cuda(p)
        row = p["schedule"][i]
        donor = row["donor"]
        if donor is None:
            dry,reference = (x.to(DEVICE) for x in base.example(media[i],("natural",row["view"])))
            if expand is not None:
                dry,reference = expand(dry,reference)
        else:
            if donor not in ids or p["schedule"][donor]["artist"]==row["artist"]:
                raise ValueError("Invalid donor")
            a,b = (tuple(t.to(DEVICE) for t in intervention(media[j],"natural")) for j in (i,donor))
            change = transition(a,b,row["view"])
            dry,reference = (torch.stack(pair) for pair in zip(a,change,strict=True))
        rows = capture_fn(p,peers,dry,reference)
        cache[i] = rows
        receipts.append(dict(index=i,sha256=base.digest(rows)))
        if len(cache)%20==0:
            print("Shard",shard,"features",len(cache),"of",PER_SHARD,torch.cuda.memory_allocated(),flush=True)
    return cache,receipts
