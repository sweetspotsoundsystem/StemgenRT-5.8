"""Use the adaptive stereo filter cache for aligned and reflected power."""
from . import adaptive_remix_data as frozen, modulation_remix as model

SEED, H, DEVICE = 2026121443,model.H,frozen.DEVICE
RELEASE, base, prior = frozen.RELEASE,frozen.base,frozen.prior
WARM, SAMPLES, LENGTH = frozen.WARM,frozen.SAMPLES,frozen.LENGTH
require_cuda,verify_parents,load_peers = frozen.require_cuda,frozen.verify_parents,frozen.load_peers
SHARDS,BATCHES,PER_SHARD = frozen.SHARDS,frozen.BATCHES,frozen.PER_SHARD
protocol,catalogue,validate = frozen.protocol,frozen.catalogue,frozen.validate
_cache, check, capture, prepare = frozen._cache,frozen.check,frozen.capture,frozen.prepare


def predict(peers,rows,adapter=None):
    original,extended,dry = rows[3:6]
    if adapter is None:
        return original[...,H:]
    weights = adapter(rows[:3],extended,original)
    bank = adapter.carriers(extended,original)
    return model.apply_filters(dry,bank[...,H:],bank[...,:H],weights,adapter.window)
