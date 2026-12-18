"""Cache the existing global and local outputs aligned to the same frozen estimates."""
from functools import partial

import torch

from . import band_state_remix as model
from . import worker_remix_data as cached

SEED,H,DEVICE = cached.SEED,cached.H,cached.DEVICE
RELEASE = cached.RELEASE
WARM,SAMPLES,LENGTH = cached.WARM,cached.SAMPLES,cached.LENGTH
require_cuda,verify_parents,load_peers = cached.require_cuda,cached.verify_parents,cached.load_peers
SHARDS,BATCHES,PER_SHARD = cached.SHARDS,cached.BATCHES,cached.PER_SHARD
base,prior = cached.base,cached.prior
protocol,catalogue = cached.protocol,cached.catalogue
LEAD,PRE = cached.LEAD,cached.PRE
_cache = partial(cached._cache,summaries=model.original)
check = partial(cached.check,memory_size=model.VALUES)


def validate(plan):
    if (model.H!=H or model.SHAPES!=cached.model.SHAPES or model.VALUES!=cached.model.VALUES+5200
            or model.GLOBAL!=cached.model.GLOBAL or model.LOCAL!=(1,6,10) or PRE!=(model.HISTORY+2)*H):
        raise ValueError("The worker cache no longer matches the local state transfer")
    cached.validate(plan)


@torch.no_grad()
def capture(p,peers,dry,truth):
    require_cuda(p)
    if (torch.is_inference_mode_enabled() or dry.shape!=(2,2,LENGTH)
            or truth.shape!=(2,4,2,LENGTH) or dry.device!=DEVICE or truth.device!=DEVICE):
        raise ValueError("Two full CUDA inputs required")
    rows = _cache(peers,dry,truth,WARM,lambda:require_cuda(p))
    check(rows,2,SAMPLES)
    return rows


prepare = partial(prior.prepare,capture_fn=capture)


def predict(peers,rows,adapter=None):
    if adapter is not None and type(adapter) is not model.BandStateRemix:
        raise ValueError("Expected the band state adapter")
    return cached.predict(peers,rows,adapter)
