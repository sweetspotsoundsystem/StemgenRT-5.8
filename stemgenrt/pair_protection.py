"""Limit each rhythm-to-Other transfer on the current stereo hop.

For a transfer from r to d, requiring both sources to stay within their
old distances to silence and to the mixture x gives four inequalities.
Writing h=d-r and m=d+r-x, they are equivalent to

    ||u||^2 + <h,u> + |<x,u>| + |<m,u>| <= 0.

A nonnegative taper w <= 1 permits using the weighted inner product in
that expression and returning w*u. The squared norm can only shrink
further. The special case perpendicular to both x and m is a single ball.
All decisions use predicted waveforms, followed by checking the actual
float32 outputs including the recomputed mixture residual.
"""
from itertools import product

import torch
from torch.nn import functional as F

HOP = 128
FADE = 16
METHODS = ("line", "orthogonal", "intersection")
RETREAT = 2.**-12


def taper(x, offset=0):
    if type(offset) is not int or not 0 <= offset < HOP:
        raise ValueError("Expected a starting position within one physical hop")
    n = x.size(-1)
    j = torch.arange(n, device=x.device)
    phase = (j+offset) % HOP
    t = torch.minimum(torch.minimum(phase, HOP-1-phase), torch.minimum(j, n-1-j))
    return .5 - .5*torch.cos(torch.pi*t.clamp(max=FADE).double()/FADE)


def inner(x, y, w):
    return (x*y*w).sum((-1, -2), keepdim=True)


def unit(x, w):
    return x / inner(x, x, w).clamp_min(1.e-250).sqrt()


def drop(x, normal, w):
    return x - inner(x,normal,w)*normal


def transfer(x, d, r, desired, w, mode):
    """Project from a paired source, using only current-hop inner products."""
    if mode not in METHODS:
        raise ValueError("Unknown pair projection")
    h, m = d-r, d+r-x
    if mode=="line":
        power = inner(desired,desired,w)
        cost = inner(h,desired,w)+inner(x,desired,w).abs()+inner(m,desired,w).abs()
        fraction = (-cost/power.clamp_min(1.e-250)).clamp(0.,1.)
        return w*(fraction*(1.-RETREAT))*desired

    first = unit(x,w)
    second = drop(m,first,w)
    both = torch.where(inner(second,second,w)>1.e-24*inner(m,m,w),unit(second,w),0.)
    alone = unit(m,w)
    zero = torch.zeros_like(desired)
    best = zero
    best_cost = inner(desired,desired,w)
    # If a sign vanishes, impose that equality by restricting to its orthogonal plane.
    faces = ((0,0),) if mode=="orthogonal" else product((0,1,-1), repeat=2)
    for sx, sm in faces:
        z = desired
        normal = .5*(h + sx*x + sm*m)
        if sx==0:
            normal,z = drop(normal,first,w),drop(z,first,w)
        if sm==0:
            q = both if sx==0 else alone
            normal,z = drop(normal,q,w),drop(z,q,w)
        shifted = z + normal
        norm = inner(shifted,shifted,w).clamp_min(1.e-250)
        scale = (inner(normal,normal,w)/norm).clamp(max=1.).sqrt()
        u = shifted*scale-normal
        cost = inner(desired-u,desired-u,w)
        valid = cost<best_cost
        if sx:
            valid &= sx*inner(x,u,w)>=0
        if sm:
            valid &= sm*inner(m,u,w)>=0
        best = torch.where(valid,u,best)
        best_cost = torch.where(valid,cost,best_cost)
    # A point strictly inside all four original balls when this component is nonzero.
    anchor = -.5*drop(drop(h,first,w),both,w)
    retreat = (inner(best,best,w)/inner(anchor,anchor,w).clamp_min(1.e-250)).sqrt().clamp(max=RETREAT)
    return w*(best+retreat*(anchor-best))


def energy(z):
    return z.double().contiguous().square().sum((-1,-2),keepdim=True)


def safe(y, parent, dry):
    return ((energy(y)<=energy(parent)) &
            (energy(y.double()-dry.double())<=energy(parent.double()-dry.double())))


# With binary64 distances and at most 256 nonnegative summands, this
# dominates reduction-order roundoff. An unchanged vector is safe exactly.
INWARD = 2.**-36


def inward(y, parent, dry):
    """A modified stereo vector must be strictly inside both original balls."""
    same = (y == parent).all(-1, keepdim=True).all(-2, keepdim=True)
    margin = 1.-INWARD
    return same | ((energy(y) <= margin*energy(parent)) &
                   (energy(y.double()-dry.double()) <= margin*energy(parent.double()-dry.double())))


def return_certified(y, parent, dry):
    """Keep the entire original hop if even one changed stem is ambiguous."""
    keep = inward(y, parent, dry).all(1, keepdim=True)
    return torch.where(keep, y, parent)


def ordered(dry, parent, candidate, window, mode, order):
    stems = list(parent.unbind(1))
    for j in order:
        current, other = stems[j], stems[3]
        change = transfer(dry.double(), current.double(), other.double(),
                          candidate[:,j].double()-current.double(), window, mode)
        updated = (current.double()+change).float()
        d,b,v = stems[:3]
        if j==0:
            d = updated
        else:
            b = updated
        residual = dry - ((d+b)+v)
        ok = safe(updated,current,dry) & safe(residual,other,dry)
        stems[j] = torch.where(ok,updated,current)
        stems[3] = torch.where(ok,residual,other)
    return torch.stack(stems,1)


def protect(dry, base, candidate, mode="intersection", *, offset=0):
    """Protect each hop with fixed Vocals, including a possible final partial hop."""
    if (dry.ndim!=3 or dry.size(1)!=2 or dry.size(-1)<1 or
            base.shape!=candidate.shape or base.shape!=(len(dry),4,2,dry.size(-1))
            or any(x.device!=dry.device or x.dtype!=torch.float32 or not torch.isfinite(x).all()
                   for x in (dry,base,candidate))):
        raise ValueError("Expected finite stereo float32 and four aligned estimates")
    if not torch.equal(base[:,3],dry-((base[:,0]+base[:,1])+base[:,2])):
        raise ValueError("Incorrect original residual")
    if not torch.equal(candidate[:,2],base[:,2]):
        raise ValueError("Vocals must bypass this correction")
    window = taper(dry,offset)
    n = dry.size(-1)
    def frames(x):
        y = F.pad(x,(offset,-(offset+n)%HOP)).unflatten(-1,(-1,HOP))
        return y.transpose(-2,-3) if y.ndim>2 else y

    x,p,z = (frames(t) for t in (dry,base,candidate))
    w = frames(window).unsqueeze(-2)
    one = ordered(x,p,z,w,mode,(0,1))
    two = ordered(x,p,z,w,mode,(1,0))
    d,b = (.5*(one[:,:2].double()+two[:,:2].double())).float().unbind(1)
    v = p[:,2]
    center = torch.stack((d,b,v,x-((d+b)+v)),1)
    # Keep the protected first order if rounding spoils a constraint at the midpoint.
    valid = safe(center,p,x[:,None]).all(1,keepdim=True)
    proposal = torch.where(valid,center,one)
    output = return_certified(proposal,p,x[:,None])
    if not safe(output,p,x[:,None]).all():
        raise ArithmeticError("Uncertified output")
    separated = output.transpose(-2,-3).flatten(-2)[...,offset:offset+n]
    if (not torch.equal(separated[:,2],base[:,2])
            or not torch.equal(separated[:,3],dry-((separated[:,0]+separated[:,1])+separated[:,2]))):
        raise ArithmeticError("Lost exact residual or Vocal bypass")
    return separated
