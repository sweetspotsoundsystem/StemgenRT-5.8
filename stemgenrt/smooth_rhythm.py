"""Project Bass changes into a small basis that has zero slope and value at both hop ends."""
import math

import torch
from torch.nn import functional as F

from . import pair_protection as guard

HOP = guard.HOP
MODES = ("none", "smooth")
BANDS = 4


def basis(device):
    """Orthonormalized sin(pi*t) sin(k*pi*t) for k=1..4. This fixed transform sees no audio."""
    t = torch.arange(HOP, device=device, dtype=torch.float64) * (math.pi/(HOP-1))
    window = torch.sin(t)
    columns = []
    for k in range(1, BANDS+1):
        y = window * torch.sin(k*t)
        y[0] = y[-1] = 0.
        for u in columns:
            y = y - torch.dot(y,u)*u
        columns.append(y/torch.linalg.vector_norm(y))
    return torch.stack(columns,1)


def low_change(dry, bass, other, desired, q):
    """The old orthogonal complement is unchanged, so it cancels out of all four bounds."""
    x,d,r,c = (v.double() @ q for v in (dry,bass,other,desired))
    u = guard.transfer(x,d,r,c,torch.ones_like(q[0]),"intersection")
    return u @ q.T


def ordered(dry, parent, raw, window, q, complete, order):
    stems = list(parent.unbind(1))
    for j in order:
        old,r = stems[j],stems[3]
        desired = raw[:,j].double()-old.double()
        if j==0:
            delta = guard.transfer(dry.double(),old.double(),r.double(),desired,window,"intersection")
        elif q is not None:
            delta = torch.where(complete,low_change(dry,old,r,desired,q),0.)
        else:
            continue
        updated = (old.double()+delta).float()
        d,b,v = stems[:3]
        if j==0:
            d = updated
        else:
            b = updated
        other = dry - ((d+b)+v)
        ok = guard.safe(updated,old,dry) & guard.safe(other,r,dry)
        stems[j] = torch.where(ok,updated,old)
        stems[3] = torch.where(ok,other,r)
    return torch.stack(stems,1)


def protect(dry, base, raw, mode="smooth", *, offset=0):
    """Hold Bass on incomplete hops. Preserve the original Vocal and the final float32 residual."""
    if (dry.ndim!=3 or dry.size(1)!=2 or dry.size(-1)<1 or mode not in MODES or
            base.shape!=raw.shape or base.shape!=(len(dry),4,2,dry.size(-1))
            or any(x.device!=dry.device or x.dtype!=torch.float32 or not torch.isfinite(x).all()
                   for x in (dry,base,raw))):
        raise ValueError("Expected a valid mode and finite aligned source estimates")
    if not torch.equal(base[:,3],dry-((base[:,0]+base[:,1])+base[:,2])) or not torch.equal(raw[:,2],base[:,2]):
        raise ValueError("Invalid residual or Vocal change")
    window = guard.taper(dry,offset)
    n = dry.size(-1)
    def frames(x):
        y = F.pad(x,(offset,-(offset+n)%HOP)).unflatten(-1,(-1,HOP))
        return y.transpose(-2,-3) if y.ndim>2 else y
    x,p,z = (frames(t) for t in (dry,base,raw))
    w = frames(window).unsqueeze(-2)
    complete = frames(torch.ones_like(window)).sum(-1)[:,None,None]==HOP
    q = basis(dry.device) if mode=="smooth" else None
    first = ordered(x,p,z,w,q,complete,(0,1))
    if q is None:
        proposal = first
    else:
        second = ordered(x,p,z,w,q,complete,(1,0))
        d,b = (.5*(first[:,:2].double()+second[:,:2].double())).float().unbind(1)
        v = p[:,2]
        center = torch.stack((d,b,v,x-((d+b)+v)),1)
        valid = guard.safe(center,p,x[:,None]).all(1,keepdim=True)
        proposal = torch.where(valid,center,first)
    final = guard.return_certified(proposal,p,x[:,None])
    if not guard.safe(final,p,x[:,None]).all():
        raise ArithmeticError("A float32 constraint failed")
    output = final.transpose(-2,-3).flatten(-2)[...,offset:offset+n]
    if (not torch.equal(output[:,2],base[:,2])
            or not torch.equal(output[:,3],dry-((output[:,0]+output[:,1])+output[:,2]))):
        raise ArithmeticError("Lost exact residual or Vocal bypass")
    return output
