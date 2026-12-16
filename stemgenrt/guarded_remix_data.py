"""Use the same music, crop addresses and physical edits as the centered file baseline."""
from . import guarded_remix as model, window_remix_data as parent

H, DEVICE = model.H,parent.DEVICE
RELEASE, LENGTH = parent.RELEASE,parent.LENGTH
require_cuda,verify_parents,load_peers = parent.require_cuda,parent.verify_parents,parent.load_peers
SHARDS, BATCHES, PER_SHARD = parent.SHARDS,parent.BATCHES,parent.PER_SHARD
SEED, ARTISTS = parent.SEED,parent.ARTISTS
WARM, SAMPLES, TAIL, SPAN = parent.WARM,parent.SAMPLES,parent.TAIL,parent.SPAN
PRE, POST = parent.PRE,parent.POST
original,prior,catalogue = parent.original,parent.prior,parent.catalogue
crop,check,capture,predict = parent.crop,parent.check,parent.capture,parent.predict


def geometry():
    if (PRE!=9*model.STEP or POST!=model.DELAY or (WARM-PRE)%model.STEP or POST+H>TAIL
            or model.SHAPES!=parent.model.SHAPES or model.STATES!=parent.model.STATES
            or any(model.specification(k)["offsets"]!=list(range(-6,1) if k=="local" else range(-3,4))
                   for k in model.ARMS)):
        raise ValueError("Inconsistent shared window geometry")


def protocol(first,frozen):
    geometry()
    return parent.protocol(first,frozen)


def validate(p):
    geometry()
    parent.validate(p)


def prepare(p,peers,shard):
    require_cuda(p)
    geometry()
    return parent.prepare(p,peers,shard)
