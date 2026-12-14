"""Read the same frozen filter features as the adaptive remix, including one earlier hop."""
from . import multiscale_remix as model, adaptive_remix_data as parent
from . import mask_competition_data as prior
from . import specialist_exchange_data as base

SEED = parent.SEED
H, DEVICE, RELEASE = model.H, base.DEVICE, base.RELEASE
WARM, SAMPLES, LENGTH = base.WARM, base.SAMPLES, base.LENGTH
require_cuda,verify_parents,load_peers = base.require_cuda,base.verify_parents,base.load_peers
SHARDS,BATCHES,PER_SHARD = prior.SHARDS,prior.BATCHES,prior.PER_SHARD
protocol,catalogue,validate = parent.protocol,parent.catalogue,parent.validate
_cache,check,capture,prepare = parent._cache,parent.check,parent.capture,parent.prepare


def predict(peers,rows,adapter=None):
    original,extended,dry = rows[3:6]
    if adapter is None:
        return original[...,H:]
    weights,context,gate = adapter.estimates(rows[:3],extended,original)
    return model.correct(adapter,dry,original[...,H:],original[...,:H],weights,
                         tuple(t[:,1:] for t in context),gate[:,1:])
