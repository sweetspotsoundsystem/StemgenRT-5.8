"""Cache aligned current worker states and estimates for all three GPU arms."""
from functools import partial

import torch

from . import worker_remix as model
from . import preview_remix_data as cached

SEED, H, DEVICE = cached.SEED,cached.H,cached.DEVICE
RELEASE = cached.RELEASE
WARM, SAMPLES, LENGTH = cached.WARM,cached.SAMPLES,cached.LENGTH
require_cuda,verify_parents,load_peers = cached.require_cuda,cached.verify_parents,cached.load_peers
SHARDS,BATCHES,PER_SHARD = cached.SHARDS,cached.BATCHES,cached.PER_SHARD
base,prior = cached.base,cached.prior
protocol,catalogue,validate = cached.protocol,cached.catalogue,cached.validate
LEAD = (model.HISTORY+1)*H
PRE = LEAD+H


def _cache(peers,dry,truth,start,guard,*,summaries=model.original):
    """Cache 8 preceding output hops and the corresponding worker observations."""
    n,b = dry.size(-1),dry.size(0)
    if (dry.shape!=(b,2,n) or truth.shape!=(b,4,2,n) or b<1 or n%H
            or type(start) is not int or start%H or not PRE<=start<n
            or any(t.requires_grad or t.dtype!=torch.float32 or t.device!=dry.device for t in (dry,truth))):
        raise ValueError("Expected complete hops with at least eight prior output hops")
    padded = torch.nn.functional.pad(dry,(0,H))
    state = model.stream.begin(peers,b)
    memory,outputs = [],[]
    for left in range(0,n+H,base.BLOCK):
        guard()
        values,aligned,out,state = summaries(peers,padded[...,left:left+base.BLOCK],state)
        # This call emits audio from left-H. Retain the matching GRU outputs
        # from this call, skipping the preceding hidden state at index zero.
        skip = max(0,start-PRE+H-left)
        if skip<aligned.size(-1):
            memory.append(values[:,1+skip//H:])
            outputs.append(out[...,skip:])
    kept = (dry[...,start-PRE:],dry[...,start:],truth[...,start:])
    return (torch.cat(memory,1).contiguous(),torch.cat(outputs,-1).contiguous(),
            *(t.clone(memory_format=torch.contiguous_format) for t in kept))


def check(rows,batch,samples,*,memory_size=model.VALUES):
    size = samples+PRE
    shapes = [(batch,size//H,memory_size),(batch,model.source.INPUTS,2,size),
              (batch,2,size),(batch,2,samples),(batch,4,2,samples)]
    if (batch<1 or samples<=0 or samples%H or len(rows)!=5 or any(
            x.shape!=shape or x.dtype!=torch.float32 or x.device!=DEVICE or not x.is_contiguous()
            or x.is_inference() or x.requires_grad or not torch.isfinite(x).all()
            for x,shape in zip(rows,shapes,strict=True))):
        raise ArithmeticError("Missing or invalid frozen CUDA history")
    memory,original,extended,dry,_ = rows
    if not torch.equal(extended[...,PRE:],dry):
        raise ArithmeticError("Incorrect alignment of the measured interval")
    if memory.abs().amax()>1.00001:
        raise ArithmeticError("Unexpected worker GRU output")
    a,b,v,r = original[:,:4].unbind(1)
    if not torch.equal(r,extended-((a+b)+v)):
        raise ArithmeticError("Incorrect reference residual")
    a,b,v,r = original[:,4:].unbind(1)
    incoming = torch.nn.functional.pad(extended[...,H:],(0,H))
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
    memory,original,extended = rows[:3]
    if adapter is None:
        return original[:,:4,:,LEAD+H:]
    # Recreate the six prior embeddings with the current network at every step.
    history = original[:,:4,:,:2*H]
    context = adapter.initial(original.size(0))[1]
    y,_,_ = adapter(extended[...,2*H:],original[...,2*H:],history,context,memory[:,1:])
    return y[...,model.HISTORY*H:]
