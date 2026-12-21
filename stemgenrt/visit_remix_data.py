"""Reuse the aligned CUDA feature pipeline with separate offsets on successive visits."""
from . import stem_attention_remix_data as cached
from . import live_visits as fresh
from .peer_readout_training import read,sha

SEED,H,DEVICE = cached.SEED,cached.H,cached.DEVICE
RELEASE = cached.RELEASE
WARM,SAMPLES,LENGTH = cached.WARM,cached.SAMPLES,cached.LENGTH
require_cuda,verify_parents,load_peers = cached.require_cuda,cached.verify_parents,cached.load_peers
SHARDS,BATCHES,PER_SHARD = cached.SHARDS,cached.BATCHES,cached.PER_SHARD
base,prior = cached.base,cached.prior
catalogue = cached.catalogue
LEAD,PRE = cached.LEAD,cached.PRE
_cache,check,capture,predict = cached._cache,cached.check,cached.capture,cached.predict


def protocol(band,frozen):
    plan = cached.protocol(band,frozen)
    return plan|dict(visits=fresh.visits(plan,band))


def validate(p):
    cached.validate(p)
    validate_visits(p)


def validate_visits(p):
    ref = p["schedule_source"]
    if sha(ref["path"])!=ref["sha256"]:
        raise ValueError("Original schedule changed")
    expected = fresh.visits(p,read(ref["path"]))
    if p.get("visits")!=expected:
        raise ValueError("The registered visit schedule has changed")
    for page in range(fresh.PAGES):
        fresh.plan_for_page(p,page)


def prepare(p,peers,page):
    require_cuda(p)
    update,shard = fresh.plan_for_page(p,page)
    cache,receipt = cached.prepare(update,peers,shard)
    evidence = []
    for clip in receipt:
        row = update["schedule"][clip["index"]]
        j = row["donor"]
        donor = None if j is None else update["schedule"][j]["offset"]
        evidence.append(clip|dict(offset=row["offset"],donor_offset=donor))
    require_cuda(p)
    return cache,evidence
