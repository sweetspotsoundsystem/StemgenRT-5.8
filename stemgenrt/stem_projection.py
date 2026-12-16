"""Limit changes to complete stereo foregrounds after overlap-add on a file deck."""
import torch

from . import credit_limits as balls
from .window_spectrum import STEP

EDGE = 16
ROUND_DB = balls.ROUND_DB


def taper():
    index = torch.arange(STEP,dtype=torch.float32)
    t = torch.minimum(index,index.flip(0)).clamp_max(EDGE)/EDGE
    return torch.sin((torch.pi/2.)*t).square()


def blocks(x):
    """Keep both channels of each 512-sample interval in the same reduction."""
    return x.reshape(*x.shape[:3],-1,STEP).transpose(2,3).contiguous()


def protect(dry,original,candidate,weight,both):
    """Constrain every foreground independently. The residual is recomputed by the caller.

    The tapered squared distances of the projected point cannot exceed the
    corresponding distances of the original. At each sample interpolate from
    the original with the same weight. Convexity gives the unweighted bound
    over the complete block. Check again in float32 after interpolation.
    """
    if not torch.jit.is_tracing():
        if (original.ndim!=4 or original.shape[1:3]!=(3,2) or candidate.shape!=original.shape
                or dry.shape!=original[:,0].shape or weight.shape!=(STEP,) or type(both) is not bool
                or min(original.shape)<1 or original.size(-1)%STEP
                or any(t.dtype!=torch.float32 or t.device!=dry.device for t in (dry,original,candidate,weight))):
            raise ValueError("Need aligned stereo foregrounds, one dry deck and a block taper")
    p,q = blocks(original),blocks(candidate)
    x = blocks(dry.unsqueeze(1))

    def distance(t):
        return ((t*weight)*t).sum((-1,-2),keepdim=True)

    if both:
        z = balls.intersection(x,p,q,weight)
    else:
        r = q-x
        z = q+(balls.radial(r,distance(r),distance(p-x))-r)
    y = p+weight*(z-p)
    before,after = balls.energies(p,x),balls.energies(y,x)
    valid = after<=(1.+balls.ROUND)*before
    accept = valid.all(-1) if both else valid[...,1]
    checked = torch.where(accept[...,None,None],y,p)
    return checked.transpose(2,3).flatten(-2)
