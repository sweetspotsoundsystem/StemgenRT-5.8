"""Use identical frozen features, warmup and targets for all three versions."""
from . import occupancy_remix as model
from . import overlap_remix_data as cached
from .specialist_exchange_training import SupervisedPrediction

SEED, H, DEVICE = cached.SEED,cached.H,cached.DEVICE
RELEASE = cached.RELEASE
WARM, SAMPLES, LENGTH = cached.WARM,cached.SAMPLES,cached.LENGTH
require_cuda,verify_parents,load_peers = cached.require_cuda,cached.verify_parents,cached.load_peers
SHARDS,BATCHES,PER_SHARD = cached.SHARDS,cached.BATCHES,cached.PER_SHARD
base,prior = cached.base,cached.prior
protocol,catalogue,validate = cached.protocol,cached.catalogue,cached.validate
_cache,check,capture,prepare = cached._cache,cached.check,cached.capture,cached.prepare


def predict(peers,rows,adapter=None):
    original,extended,dry = rows[3:6]
    if adapter is None:
        return original[:,:4,:,H:]
    weights,logits = adapter.estimate(rows[:3],extended,original)
    value = model.correct(adapter,dry,original[...,H:],original[...,:H],weights,logits[:,1:])
    return SupervisedPrediction(value,logits[:,1:])
