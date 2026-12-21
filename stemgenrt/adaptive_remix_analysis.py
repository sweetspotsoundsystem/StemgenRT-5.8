"""Trace a fixed adaptive remix into six disjoint groups of filter coefficients.

Only the additive waveform correction is partitioned. All group measurements
use the same predicted coefficients and unaltered specialist histories.
"""
import torch
from torch.nn import functional as F

from . import adaptive_remix as model, adaptive_remix_evaluation as play

GROUPS = ("self_now","self_past","peer_now","peer_past","other_now","other_past")
EXTRA = ("roundoff","mask_step")
ROWS = (*GROUPS,*EXTRA)
ARMS = ("local","joint")
H,L = model.H,model.L


def selectors(device):
    """Rows are Drums, Bass, Vocals. Columns are source-major with tap first inside each source."""
    row = torch.arange(3,device=device)[:,None]
    col = torch.arange(4,device=device)[None,:]
    category = torch.where(row==col,0,torch.where(col==3,4,2))
    index = category[...,None]+(torch.arange(L,device=device)>0).long()
    return torch.stack([(index==k).reshape(3,4*L) for k in range(6)])


def split(base,past,weights,window,masks):
    """Return [group,batch,stem,channel,samples]. Use only emitted or past samples."""
    batch,t = base.size(0),base.size(-1)
    if (t<1 or t%H or tuple(base.shape)!=(batch,4,2,t) or batch<1 or past.shape!=(batch,4,2,H)
            or weights.shape!=(batch,t//H+1,2,3,4*L) or window.shape!=(H,)
            or masks.shape!=(6,3,4*L) or masks.dtype!=torch.bool or masks.device!=base.device
            or any(x.dtype!=torch.float32 or x.device!=base.device for x in (base,past,weights,window))):
        raise ValueError("Expected complete filter steps and six coefficient groups")
    matrix = model.matrix_inputs(base,past)
    both = torch.cat((weights[:,:-1],weights[:,1:]),dim=3)
    pieces = []
    for flag in masks.unbind(0):
        filtered = (both*flag.repeat(2,1))@matrix
        change = filtered[:,:,:,:3]*(1.-window)+filtered[:,:,:,3:]*window
        mid,side = change.unbind(2)
        move = model.flatten(torch.stack((mid+side,mid-side),dim=3)).double()
        pieces.append(torch.cat((move,-move.sum(1,keepdim=True)),dim=1))
    return torch.stack(pieces)


@torch.no_grad()
def trace(p,peers,adapters,dry):
    """Use the original CUDA playback and record a partition alongside it."""
    play.require_cuda(p)
    if (tuple(adapters)!=model.ARMS or dry.device!=play.DEV or dry.dtype!=torch.float32
            or dry.shape!=(1,2,play.data.LENGTH) or torch.is_grad_enabled()
            or any(a.training or a.arm!=key for key,a in adapters.items())):
        raise ValueError("Expected a registered physical CUDA passage and frozen filter banks")
    states = play.begin(peers,adapters,1)
    blocks = {k:[] for k in ("release",*model.ARMS)}
    groups = {k:[] for k in ARMS}
    select = selectors(dry.device)
    for x in F.pad(dry,(0,H)).split(play.data.base.BLOCK,-1):
        play.require_cuda(p)
        bands,signal,raw,after = model.original(peers,x,states["release"])
        states["release"] = after
        blocks["release"].append(raw)
        for key,net in adapters.items():
            past,previous = states[key][13:]
            weights = torch.cat((previous,net(bands,signal,raw)),dim=1)
            y = model.apply_filters(signal,raw,past,weights,net.window)
            blocks[key].append(y)
            if key in groups:
                groups[key].append(split(raw,past,weights,net.window,select))
            states[key] = (*after,raw[...,-H:].contiguous(),weights[:,-1:].contiguous())
    output = {k:torch.cat(seq,-1)[...,H:] for k,seq in blocks.items()}
    pieces = {k:torch.cat(seq,-1)[...,H:] for k,seq in groups.items()}
    for y in output.values():
        if (y.shape!=(1,4,2,dry.size(-1)) or not torch.isfinite(y).all()
                or not torch.equal(y[:,3],dry-((y[:,0]+y[:,1])+y[:,2]))):
            raise ArithmeticError("Invalid alignment or residual")
    if any(not torch.isfinite(t).all() for s in states.values() for t in s):
        raise ArithmeticError("Nonfinite stream state")
    return output,pieces


def reduce_parts(base,truth,filtered,masked,parts):
    """Per-output Gram matrices of the release error and eight fixed increments.

    All inputs omit the batch dimension and warmup. The last filter increment
    binds the exact measured changes despite FP32 arithmetic. The independent
    mask increment is relative to the original estimate.
    """
    n = base.size(-1)
    if (n<1 or base.shape!=(4,2,n) or parts.shape!=(6,4,2,n) or parts.dtype!=torch.float64
            or parts.device!=base.device or any(z.dtype!=torch.float32 or z.shape!=base.shape
            or z.device!=base.device for z in (base,truth,filtered,masked))):
        raise ValueError("Expected four aligned stereo estimates and six paired increments")
    x,y = base.double(),truth.double()
    e,delta,step = x-y,filtered.double()-x,masked.double()-x
    rounding = delta-parts.sum(0)
    vectors = torch.cat((e[None],parts,rounding[None],step[None]),dim=0)
    matrix = vectors.permute(1,0,2,3).flatten(-2)
    gram = matrix@matrix.transpose(1,2)
    gains = -(vectors[1:-1]*(e+(filtered.double()-y))).sum((-2,-1)).T
    # Check all five errors directly on the individual samples.
    direct = torch.stack([v.square().sum((-2,-1)) for v in
              (e,filtered.double()-y,masked.double()-y,e+.5*(step+delta),e+step+delta)],dim=1)
    if (not all(torch.isfinite(t).all() for t in (gram,gains,direct))
            or not torch.allclose(gains.sum(-1),direct[:,0]-direct[:,1],rtol=1.e-9,
                                   atol=1.e-12+1.e-11*float(direct.max()))
            or float(gram[:,7,7].sum())>1.e-11*(float(gram.diagonal(dim1=1,dim2=2).sum())
                                                  +float(x.square().sum())+1.e-16)):
        raise ArithmeticError("Unexplained waveform increment")
    row,col = torch.triu_indices(9,9,device=base.device)
    return dict(products=gram[:,row,col].tolist(),gains=gains.tolist(),direct=direct.tolist())
