"""Cache complete estimates and provisional contributions from the same CUDA call."""
from functools import partial

import torch
from torch.nn import functional as F

from . import preview_remix as model, mask_competition_data as prior
from . import specialist_exchange_data as base, specialist_exchange_stream as stream
from . import adaptive_remix_data as remix

SEED = 2026121564
H, DEVICE = model.H,base.DEVICE
RELEASE = base.RELEASE
WARM, SAMPLES, LENGTH = base.WARM,base.SAMPLES,base.LENGTH
require_cuda,verify_parents,load_peers = base.require_cuda,base.verify_parents,base.load_peers
SHARDS,BATCHES,PER_SHARD = prior.SHARDS,prior.BATCHES,prior.PER_SHARD


# The music, interventions, order, panel checks and reference are unchanged.
protocol,catalogue,validate = remix.protocol,remix.catalogue,remix.validate


def _cache(peers,dry,truth,start,guard):
    """One extra emitted hop supplies the preceding coefficients and all 128 delays."""
    n,b = dry.size(-1),dry.size(0)
    if (dry.shape!=(b,2,n) or truth.shape!=(b,4,2,n) or b<1 or n%H
            or type(start) is not int or start%H or not H<=start<n
            or any(t.requires_grad or t.dtype!=torch.float32 or t.device!=dry.device for t in (dry,truth))):
        raise ValueError("Warm, matched float32 signal and references required")
    padded = F.pad(dry,(0,H))
    state = stream.begin(peers,b)
    chunks = [[],[],[],[]]
    for left in range(0,n+H,base.BLOCK):
        guard()
        band,aligned,out,state = model.original(peers,padded[...,left:left+base.BLOCK],state)
        # This output block starts at left-H. Its first needed sample is start-H.
        skip = max(0,start-left)
        if skip>=aligned.size(-1):
            continue
        for i,q in enumerate(band):
            chunks[i].append(q[:,skip//H:])
        chunks[3].append(out[...,skip:])
    rows = [torch.cat(values,dim=dim).contiguous() for values,dim in zip(chunks,(1,1,1,-1),strict=True)]
    rows.extend(t.clone(memory_format=torch.contiguous_format) for t in (
                dry[...,start-H:],dry[...,start:],truth[...,start:]))
    return tuple(rows)


def check(rows,batch,samples):
    length = samples+H
    shapes = [(batch,length//H,n,w) for n,w in zip(model.link.BANDS,model.link.WIDTHS,strict=True)]
    shapes.extend([(batch,model.INPUTS,2,length),(batch,2,length),(batch,2,samples),(batch,4,2,samples)])
    if (batch<1 or samples<=0 or samples%H or len(rows)!=7 or any(
            x.shape!=shape or x.dtype!=torch.float32 or x.device!=DEVICE or not x.is_contiguous()
            or x.is_inference() or x.requires_grad or not torch.isfinite(x).all()
            for x,shape in zip(rows,shapes,strict=True))):
        raise ArithmeticError("Missing or invalid frozen CUDA output")
    if not torch.equal(rows[4][...,H:],rows[5]):
        raise ArithmeticError("Incorrect emitted hop history")
    a,b,v,r = rows[3][:,:4].unbind(1)
    if not torch.equal(r,rows[4]-((a+b)+v)):
        raise ArithmeticError("Incorrect reference residual")
    d,b,v,r = rows[3][:,4:].unbind(1)
    incoming = F.pad(rows[5],(0,H))
    if not torch.equal(r,incoming-((d+b)+v)):
        raise ArithmeticError("Incorrect provisional residual")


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
    original,extended,dry = rows[3:6]
    if adapter is None:
        return original[:,:4,:,H:]
    weights = adapter(rows[:3],extended,original)
    return model.apply_filters(dry,original[...,H:],original[:,:4,:,:H],weights,
                               adapter.window,adapter.arm=="trailing")
