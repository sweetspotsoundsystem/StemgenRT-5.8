"""Offline protected rhythm adjustment on aligned stereo blocks with a low Bass subspace."""
import math

import torch
from torch.nn import functional as F

from . import pair_protection as guard, smooth_rhythm as short

BLOCK = 4096
HIGHEST = 2*(BLOCK-1)*250//44100
BANDS = HIGHEST-1


def basis(device):
    """DCT-I through 250 Hz subject to zero values at the two ends.

    Trapezoidal DCT-I weights only differ from ordinary weights at the endpoints.
    An orthogonal reflection on each parity removes its endpoint component.
    This uses only fixed dimensions and no observed data.
    """
    n = torch.arange(BLOCK,device=device,dtype=torch.float64)
    k = torch.arange(HIGHEST+1,device=device,dtype=torch.float64)
    scale = torch.where(k==0,1.,2.).double().div(BLOCK-1).sqrt()
    columns = torch.cos((math.pi/(BLOCK-1))*n[:,None]*k[None,:])*scale
    for parity in (0,1):
        part = columns[:,parity::2]
        weights = scale[parity::2]
        reflection = weights/torch.linalg.vector_norm(weights)
        reflection[0] += 1.
        reflection = reflection/torch.linalg.vector_norm(reflection)
        columns[:,parity::2] = part-2.*(part@reflection)[:,None]*reflection
    q = columns[:,2:].contiguous()
    q[0] = q[-1] = 0.
    return q


def protect(dry,base,raw,*,fixed_bass=False):
    """Hold Bass on incomplete hops. Preserve the original Vocal and the final float32 residual."""
    if (dry.ndim!=3 or dry.size(1)!=2 or dry.size(-1)<1 or
            base.shape!=raw.shape or base.shape!=(len(dry),4,2,dry.size(-1))
            or any(x.device!=dry.device or x.dtype!=torch.float32 or not torch.isfinite(x).all()
                   for x in (dry,base,raw))):
        raise ValueError("Expected finite aligned source estimates")
    if not torch.equal(base[:,3],dry-((base[:,0]+base[:,1])+base[:,2])) or not torch.equal(raw[:,2],base[:,2]):
        raise ValueError("Invalid residual or Vocal change")
    n = dry.size(-1)
    j = torch.arange(n,device=dry.device)
    position = j%BLOCK
    distance = torch.minimum(torch.minimum(position,BLOCK-1-position),n-1-j)
    window = .5-.5*torch.cos(math.pi*distance.clamp(max=guard.FADE).double()/guard.FADE)
    def frames(x):
        y = F.pad(x,(0,-n%BLOCK)).unflatten(-1,(-1,BLOCK))
        return y.transpose(-2,-3) if y.ndim>2 else y
    x,p,z = (frames(t) for t in (dry,base,raw))
    w = frames(window).unsqueeze(-2)
    complete = frames(torch.ones_like(window)).sum(-1)[:,None,None]==BLOCK
    q = None if fixed_bass else basis(dry.device)
    first = short.ordered(x,p,z,w,q,complete,(0,1))
    if q is None:
        proposal = first
    else:
        second = short.ordered(x,p,z,w,q,complete,(1,0))
        d,b = (.5*(first[:,:2].double()+second[:,:2].double())).float().unbind(1)
        v = p[:,2]
        center = torch.stack((d,b,v,x-((d+b)+v)),1)
        valid = guard.safe(center,p,x[:,None]).all(1,keepdim=True)
        proposal = torch.where(valid,center,first)
    final = guard.return_certified(proposal,p,x[:,None])
    if not guard.safe(final,p,x[:,None]).all():
        raise ArithmeticError("A float32 constraint failed")
    output = final.transpose(-2,-3).flatten(-2)[...,:n]
    if (not torch.equal(output[:,2],base[:,2])
            or not torch.equal(output[:,3],dry-((output[:,0]+output[:,1])+output[:,2]))):
        raise ArithmeticError("Lost exact residual or Vocal bypass")
    return output


def proposals(dry,base,joint):
    """Compare time scale, phase response, transfer size and the joint Bass direction."""
    from . import rhythm_sum as rhythm
    own = base[:,0]+base[:,1]
    other = joint[:,0]+joint[:,1]
    weights = rhythm.smooth_weights(base)
    filtered = rhythm.correct(dry,base,own-other,weights)
    linear = rhythm.correct(dry,base,own-other,weights,filtered=False)
    stronger = rhythm.correct(dry,base,own-other,2.*weights,filtered=False)
    hybrid = rhythm.pack(dry,linear[:,0],.5*(base[:,1]+joint[:,1]),base[:,2])
    return dict(filtered=filtered,linear=linear,stronger=stronger,hybrid=hybrid)
