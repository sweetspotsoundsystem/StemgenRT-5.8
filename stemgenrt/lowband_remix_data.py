"""Use identical frozen features, warmup and targets for all three versions."""
from functools import partial

import torch

from . import lowband_remix as model
from . import preview_remix_data as cached

SEED, H, DEVICE = cached.SEED,cached.H,cached.DEVICE
RELEASE = cached.RELEASE
WARM, SAMPLES, LENGTH = cached.WARM,cached.SAMPLES,cached.LENGTH
require_cuda,verify_parents,load_peers = cached.require_cuda,cached.verify_parents,cached.load_peers
SHARDS,BATCHES,PER_SHARD = cached.SHARDS,cached.BATCHES,cached.PER_SHARD
base,prior = cached.base,cached.prior
protocol,catalogue,validate = cached.protocol,cached.catalogue,cached.validate
PRIOR = model.bank.PAST*H
LEAD = PRIOR+(model.HISTORY-1)*H
PRE = LEAD+H


def _cache(peers,dry,truth,start,guard):
    """Keep fourteen output hops before the six feature hops. Discard every earlier target."""
    if type(start) is not int or dry.ndim!=3 or not H+LEAD<=start<dry.size(-1):
        raise ValueError("Need twenty preceding hops and a nonempty target")
    raw = cached._cache(peers,dry,truth,start-LEAD,guard)
    return (*raw[:5],*(x[...,LEAD:].clone(memory_format=torch.contiguous_format) for x in raw[5:]))


def check(rows,batch,samples):
    size = samples+LEAD+H
    shapes = [(batch,size//H,n,w) for n,w in zip(model.source.link.BANDS,model.source.link.WIDTHS,strict=True)]
    shapes.extend([(batch,model.source.INPUTS,2,size),(batch,2,size),(batch,2,samples),(batch,4,2,samples)])
    if (batch<1 or samples<=0 or samples%H or len(rows)!=7 or any(
            x.shape!=shape or x.dtype!=torch.float32 or x.device!=DEVICE or not x.is_contiguous()
            or x.is_inference() or x.requires_grad or not torch.isfinite(x).all()
            for x,shape in zip(rows,shapes,strict=True))):
        raise ArithmeticError("Missing or invalid frozen CUDA history")
    if not torch.equal(rows[4][...,LEAD+H:],rows[5]):
        raise ArithmeticError("Incorrect alignment of the measured interval")
    a,b,v,r = rows[3][:,:4].unbind(1)
    if not torch.equal(r,rows[4]-((a+b)+v)):
        raise ArithmeticError("Incorrect reference residual")
    a,b,v,r = rows[3][:,4:].unbind(1)
    incoming = torch.nn.functional.pad(rows[4][...,H:],(0,H))
    if not torch.equal(r,incoming-((a+b)+v)):
        raise ArithmeticError("Pending tail and current call disagree")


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
    original,extended = rows[3:5]
    if adapter is None:
        return original[:,:4,:,LEAD+H:]
    # Recreate the six prior embeddings with the current network at every step.
    history = adapter.previous(original[:,:4,:,:PRIOR])
    context = adapter.initial(original.size(0))[1]
    y,_,_ = adapter(extended[...,PRIOR:],original[...,PRIOR:],history,context)
    return y[...,model.HISTORY*H:]
