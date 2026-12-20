"""Reuse the worker-summary cache and rebuild spectral context for the current weights."""
from . import hybrid_remix as model
from . import worker_remix_data as cached

SEED,H,DEVICE = cached.SEED,cached.H,cached.DEVICE
RELEASE = cached.RELEASE
WARM,SAMPLES,LENGTH = cached.WARM,cached.SAMPLES,cached.LENGTH
require_cuda,verify_parents,load_peers = cached.require_cuda,cached.verify_parents,cached.load_peers
SHARDS,BATCHES,PER_SHARD = cached.SHARDS,cached.BATCHES,cached.PER_SHARD
base,prior = cached.base,cached.prior
protocol,catalogue = cached.protocol,cached.catalogue
LEAD,PRE = cached.LEAD,cached.PRE
_cache,check,capture,prepare = cached._cache,cached.check,cached.capture,cached.prepare


def validate(plan):
    if (model.original is not cached.model.original or model.H!=H or model.SHAPES!=cached.model.SHAPES
            or model.VALUES!=cached.model.VALUES or PRE!=(model.HISTORY+2)*H):
        raise ValueError("The worker cache no longer matches the hybrid transfer")
    cached.validate(plan)


def predict(peers,rows,adapter=None):
    # All delayed taps lie in the same spectral history. The two summaries
    # around each hop reconstruct its filters without any separate state.
    if adapter is not None and type(adapter) is not model.HybridRemix:
        raise ValueError("Expected the hybrid waveform and spectral model")
    return cached.predict(peers,rows,adapter)
