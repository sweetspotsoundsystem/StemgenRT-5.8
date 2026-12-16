"""Reserve disjoint cuts, render the frozen estimates and retain only the required file context."""
from collections import Counter,defaultdict
from itertools import zip_longest
import hashlib
import random

import torch
from torch.nn import functional as F

from . import window_remix as model, mask_competition_data as prior
from . import specialist_exchange_data as base, specialist_exchange_stream as stream
from . import protected_drums_data as transfer, adaptive_remix_data as matched, rhythm_frozen
from .peer_readout_training import allowed, read, sha
from .rhythm_measurements import KINDS, ROLES, intervention

H, DEVICE = model.H,base.DEVICE
RELEASE, LENGTH = base.RELEASE,base.LENGTH
require_cuda,verify_parents,load_peers = base.require_cuda,base.verify_parents,base.load_peers
MODES,CUT_PHASE = prior.MODES,prior.CUT_PHASE
PRE = 9*model.STEP
POST = model.DELAY
QUOTA={"commercial_training":140,"musdb18hq_train":70,"moisesdb_train":70}
SHARDS=8
WIDTH=sum(QUOTA.values())
PASSES=4
BATCHES=WIDTH*PASSES//2
WARM,SAMPLES,TAIL=88064,65536,4096
SPAN=WARM+SAMPLES+TAIL
SEED=2026121611
PER_SHARD = WIDTH
ARTISTS = 70


def rank(*labels):
    return hashlib.sha256(repr((SEED,*labels)).encode()).digest()


def reserve(first,previous):
    for field in ("fit_songs","excluded","forbidden_artists"):
        if first[field]!=previous[field]:raise ValueError("training catalogues differ")
    d={k:[tuple(t) for t in ranges] for k,ranges in previous["excluded"].items()}
    ids={t["id"] for t in previous["fit_songs"]}
    if len(ids)!=len(previous["fit_songs"]) or not ids.issubset(d):
        raise ValueError("Missing exclusions or duplicate recording")
    for p in (first,previous):
        for old in p["schedule"]:
            at=old["offset"]
            if old["id"] not in ids or type(at) is not int or at<0:
                raise ValueError("Invalid earlier address")
            d[old["id"]].append((at,at+WARM+SAMPLES))
    return d


def candidates(previous,banned):
    grouped=defaultdict(lambda:defaultdict(list))
    for song in previous["fit_songs"]:
        key=song["id"]
        if (song["artist"] in previous["forbidden_artists"] or song["root"] not in QUOTA
                or key not in banned):
            raise ValueError("invalid artist, collection or recording")
        slots=[]
        after=0
        for at in range(65536,song["frames"]-SPAN-32768+1,4096):
            if at>=after and all(at>=end or at+SPAN<=start for start,end in banned[key]):
                slots.append((key,at))
                after=at+SPAN
        if slots:
            group=grouped[song["root"]][song["artist"]]
            group.append(sorted(slots,key=lambda v:rank("time",*v)))
    return grouped


def spread(groups):
    shards=[[] for _ in range(SHARDS)]
    artist_counts=Counter()
    for root,amount in QUOTA.items():
        artists=groups[root]
        buckets={}
        for artist,tracks in artists.items():
            tracks=sorted(tracks,key=lambda q:rank("track",q[0][0]))
            buckets[artist]=[x for row in zip_longest(*tracks) for x in row if x is not None]
        take=Counter()
        for i in range(42):
            for artist in sorted(artists,key=lambda k:rank("artist",root,i,k)):
                if len(buckets[artist])>i:take[artist]+=1
                if sum(take.values())==amount*SHARDS:break
            if sum(take.values())==amount*SHARDS:break
        if sum(take.values())!=amount*SHARDS:raise ValueError("not enough disjoint training cuts")
        # A full tour of the shortest rows preserves equal sizes up to one.
        for a in sorted(take,key=lambda k:rank("row",k)):
            for k in range(0,take[a],SHARDS):
                ranking=sorted(range(SHARDS),key=lambda s:(len(shards[s]),rank("shard",a,k,s)))
                for s,(key,at) in zip(ranking,buckets[a][k:min(k+SHARDS,take[a])]):
                    shards[s].append(dict(artist=a,id=key,offset=at))
                    artist_counts[a]+=1
        if not all(sum(1 for row in q if row["artist"] in artists)==amount for q in shards):
            raise ValueError("unequal recording groups")
    if len(artist_counts)!=70 or max(artist_counts.values())>42:raise ValueError("missing or overused artist")
    return shards


def different(a,b,artist,rng):
    for _ in range(4096):
        rng.shuffle(b)
        if all(artist(x)!=artist(y) for x,y in zip(a,b,strict=True)):return
    raise ValueError("could not assign separate artists")


def schedule(first,previous,kinds):
    blocked=reserve(first,previous)
    selected=spread(candidates(previous,blocked))
    if tuple(kinds)!=KINDS[1:]:raise ValueError("need eight single-source edits")
    rng=random.Random(SEED)
    rows=[]
    batches=[]
    for shard,entries in enumerate(selected):
        start=len(rows)
        rng.shuffle(entries)
        even=list(range(start,start+WIDTH,2))
        odd=list(range(start+1,start+WIDTH,2))
        donors=even.copy()
        artist=lambda i:entries[i-start]["artist"]
        different(odd,donors,artist,rng)
        for j,idx in enumerate(even):
            rows.append(entries[idx-start]|dict(donor=None,view=kinds[(shard*(WIDTH//2)+j)%8]))
            rows.append(entries[idx+1-start]|dict(donor=donors[j],view=("cut","fade")[(j+shard)%2]))
        for _ in range(PASSES):
            rng.shuffle(even)
            for _ in range(4096):
                rng.shuffle(odd)
                if all(len({artist(x),artist(y),artist(rows[y]["donor"])})==3 for x,y in zip(even,odd,strict=True)):break
            else:raise ValueError("no three-artist update")
            batches.extend([x,y] for x,y in zip(even,odd,strict=True))
    return rows,batches


def protocol(bands,frozen):
    previous = matched.protocol(bands,frozen)
    if (WARM!=base.WARM or SAMPLES!=base.SAMPLES or PRE>WARM or POST+H>TAIL
            or (WARM-PRE)%model.STEP or set(QUOTA)!={v["root"] for v in previous["fit_songs"]}):
        raise ValueError("Inconsistent window geometry or recording inventories")
    items,order = schedule(bands,previous,KINDS[1:])
    return previous|dict(schedule=items,order=order)


def catalogue(p,reserved):
    original = prior.catalogue(p)
    assessment = transfer.catalogue(p,p["fit_songs"],reserved)
    if len(original)!=1126 or len(assessment)!=585 or len(original|assessment)!=1447:
        raise ValueError("Physical training or evaluation inventory changed")
    return original|assessment


def validate(p):
    bands,frozen = (transfer.bound(p,p[k]) for k in ("schedule_source","transfer_source"))
    if frozen["trained"]["bands"]["plan"]!=p["schedule_source"]:
        raise ValueError("Changed training inventory")
    base.validate(bands)
    transfer.validate(frozen)
    expected = protocol(bands,frozen)
    if any(p[k]!=v for k,v in expected.items()):
        raise ValueError("Modified addresses, populations or training order")
    reserved = transfer.bound(p,frozen["catalogues"]["reserved"])
    files = catalogue(p,reserved["songs"])
    for doc in (*p["models"].values(),p["manifest"]):
        files[doc["path"]] = doc["sha256"]
    if any(p["input_bindings"].get(k)!=v for k,v in files.items()):
        raise ValueError("Unbound audio or model")
    parent = p["frozen_result"]
    if (sha(parent["path"])!=parent["sha256"] or p["input_bindings"].get(parent["path"])!=parent["sha256"]
            or read(parent["path"])["plan_sha256"]!=p["transfer_source"]["sha256"]):
        raise ValueError("Different comparison endpoint")
    allowed(p)


def transition(a,b,mode):
    """The dry mixture and its four stems share one physical fader trajectory."""
    if mode not in MODES or len(a)!=2 or len(b)!=2:
        raise ValueError("Expected two decks and a registered transition")
    device = a[0].device
    if any(x.shape!=shape or x.dtype!=torch.float32 or x.requires_grad or x.device!=device
           for deck in (a,b) for x,shape in zip(deck,((2,SPAN),(4,2,SPAN)),strict=True)):
        raise ValueError("Misaligned deck audio")
    t = torch.arange(SPAN,device=device,dtype=torch.int64)-WARM
    if mode=="cut":
        return tuple(torch.where(t<CUT_PHASE,x,y) for x,y in zip(a,b,strict=True))
    phase = t.clamp(0,SAMPLES-1).float()/(SAMPLES-1)
    u = torch.cos(phase*(torch.pi/2)).masked_fill(t>=SAMPLES-1,0.)
    v = torch.sin(phase*(torch.pi/2)).masked_fill(t<=0,0.)
    return tuple(x*u+y*v for x,y in zip(a,b,strict=True))


def example(media,view):
    if (view not in KINDS[1:] or set(media)!={"mixture",*ROLES}
            or any(x.shape!=(2,SPAN) or x.device.type!="cpu" or x.dtype!=torch.float32
                   or not torch.isfinite(x).all() for x in media.values())):
        raise ValueError("Invalid intervention or recording")
    first,second = (intervention(media,k) for k in ("natural",view))
    return tuple(torch.stack(t) for t in zip(first,second,strict=True))


def original(peers,dry,guard,check_step=None):
    """Deliver the same complete estimates used by the release, including its flush."""
    history = stream.begin(peers,dry.size(0))
    chunks = []
    for x in F.pad(dry,(0,H)).split(base.BLOCK,-1):
        guard()
        before = history
        y,history = stream.render(peers,None,x,history)
        if check_step is not None:
            check_step(peers,x,before,y,history)
        chunks.append(y)
    if any(not torch.isfinite(t).all() for t in history):
        raise ArithmeticError("Nonfinite recurrent state")
    return torch.cat(chunks,-1)[...,H:]


def crop(estimates,dry,truth,start,size):
    b,n = dry.size(0),dry.size(-1)
    if (b<1 or dry.shape!=(b,2,n) or truth.shape!=(b,4,2,n) or estimates.shape!=truth.shape
            or type(start) is not int or type(size) is not int or start<PRE or start%model.STEP
            or size<=0 or size%model.STEP or start+size+POST>n
            or any(x.requires_grad or x.dtype!=torch.float32 or x.device!=dry.device
                   for x in (dry,truth,estimates))):
        raise ValueError("Insufficient history or misaligned data")
    analyzed = slice(start-PRE,start+size+POST)
    scored = slice(start,start+size)
    return tuple(x.clone(memory_format=torch.contiguous_format) for x in (
                estimates[...,analyzed],dry[...,analyzed],dry[...,scored],truth[...,scored]))


def check(rows,batch,samples):
    length = samples+PRE+POST
    shapes = ((batch,4,2,length),(batch,2,length),(batch,2,samples),(batch,4,2,samples))
    if (batch<1 or samples<=0 or samples%model.STEP or len(rows)!=4 or any(
            t.shape!=shape or t.dtype!=torch.float32 or t.device!=DEVICE or not t.is_contiguous()
            or t.is_inference() or t.requires_grad or not torch.isfinite(t).all()
            for t,shape in zip(rows,shapes,strict=True))):
        raise ArithmeticError("Missing or invalid CUDA estimates")
    if not torch.equal(rows[1][...,PRE:-POST],rows[2]):
        raise ArithmeticError("Incorrect training interval")
    a,b,v,r = rows[0].unbind(1)
    if not torch.equal(r,rows[1]-((a+b)+v)):
        raise ArithmeticError("Incorrect reference residual")


@torch.no_grad()
def capture(p,peers,dry,truth):
    require_cuda(p)
    if (torch.is_inference_mode_enabled() or dry.shape!=(2,2,SPAN)
            or truth.shape!=(2,4,2,SPAN) or dry.device!=DEVICE or truth.device!=DEVICE):
        raise ValueError("Two full CUDA inputs required")
    rows = crop(original(peers,dry,lambda:require_cuda(p)),dry,truth,WARM,SAMPLES)
    check(rows,2,SAMPLES)
    return rows


def predict(peers,rows,adapter=None):
    if adapter is None:
        return rows[0][...,PRE:-POST]
    y,_ = adapter(rows[1],rows[0])
    return y[...,PRE+POST:]


def prepare(p,peers,shard,*,capture_fn=capture):
    require_cuda(p)
    if type(shard) is not int or not 0<=shard<SHARDS:
        raise ValueError("Unexpected shard")
    ids = range(shard*PER_SHARD,(shard+1)*PER_SHARD)
    songs = {r["id"]:r for r in p["fit_songs"]}
    tracks = base.corpus.tracks(p)
    groups,media = defaultdict(list),{}
    for i in ids:
        groups[p["schedule"][i]["id"]].append(i)
    for key,indices in groups.items():
        require_cuda(p)
        row = songs[key]|dict(offsets=[p["schedule"][i]["offset"] for i in indices])
        cuts = rhythm_frozen.read_song(p,tracks,row,SPAN)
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
            dry,reference = (x.to(DEVICE) for x in example(media[i],row["view"]))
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
