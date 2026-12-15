"""Cache the original estimates with a normalized 16-sample means from preceding hops on CUDA."""
from functools import partial

import torch

from . import dilated_remix as model, mask_competition_data as prior
from . import specialist_exchange_data as base
from . import adaptive_remix_data as remix

SEED = 2026121431
H, DEVICE = model.H,base.DEVICE
RELEASE = base.RELEASE
WARM, SAMPLES, LENGTH = base.WARM,base.SAMPLES,base.LENGTH
require_cuda,verify_parents,load_peers = base.require_cuda,base.verify_parents,base.load_peers
SHARDS,BATCHES,PER_SHARD = prior.SHARDS,prior.BATCHES,prior.PER_SHARD


# The music, interventions, order, panel checks and reference are unchanged.
protocol,catalogue,validate = remix.protocol,remix.catalogue,remix.validate


def _cache(peers,dry,truth,start,guard):
    """Save the normalized history for the preceding temporal knot, then the usual rows."""
    delay = model.KEEP*H
    if type(start) is not int or not delay+H<=start<dry.size(-1):
        raise ValueError("The preceding filter needs 32 earlier emitted hops")
    raw = remix._cache(peers,dry,truth,start-delay,guard)
    history = model.compress(raw[3][...,:delay])
    bands = tuple(x[:,model.KEEP:].clone(memory_format=torch.contiguous_format) for x in raw[:3])
    original,extended,mixture,target = (y[...,delay:].clone(memory_format=torch.contiguous_format)
                                        for y in raw[3:])
    return (*bands,original,extended,history.contiguous(),mixture,target)


def check(rows,batch,samples):
    if len(rows)!=8:
        raise ArithmeticError("Missing waveform history")
    remix.check((*rows[:5],*rows[6:]),batch,samples)
    history = rows[5]
    if (history.shape!=(batch,2,model.KEEP*model.POINTS,4) or history.device!=DEVICE
            or history.dtype!=torch.float32 or not history.is_contiguous() or history.is_inference()
            or history.requires_grad or not torch.isfinite(history).all()):
        raise ArithmeticError("Invalid frozen physical history")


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
    original,extended,history,dry = rows[3:7]
    if adapter is None:
        return original[...,H:]
    weights,readout,cap = adapter.coefficients(rows[:3],extended,original)
    # Recompute the entire changing temporal stack. Only the normalized
    # input is fixed. No activation from a previous optimizer step is reused.
    inputs = torch.cat((history,model.compress(original)),dim=2)
    _,_,memory,prior = adapter.initial(dry.size(0))
    encoded,_ = adapter.temporal(inputs,memory)
    valid = encoded[:,:,model.KEEP*model.POINTS:]
    adjust,_ = model.synthesize(valid,readout,cap,prior,adapter.ramp)
    return model.correct(dry,original[...,H:],original[...,:H],weights,adjust[...,H:],adapter.window)
