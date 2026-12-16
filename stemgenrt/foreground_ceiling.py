"""Relax one distance limit when a released foreground explains enough of a file block."""
import torch

from . import credit_limits as balls
from . import stem_projection as fixed

EDGE,ROUND_DB,STEP = fixed.EDGE,fixed.ROUND_DB,fixed.STEP
taper,blocks = fixed.taper,fixed.blocks
LOW,HIGH,MAX_EXTRA = 1./16.,1./4.,1.
ARMS = ("local","joint","uniform")


def allowance(x,ref,arm):
    """Extra permitted power as a fraction of the released foreground power.

    A scaled copy of the input can remove substantial energy when subtracted.
    Require the estimate itself to carry energy too. Negative evidence always
    closes the limit. A cubic joins the two plateaus with zero slope.
    """
    if arm=="uniform":
        return torch.full_like(ref[...,0],MAX_EXTRA)
    dry = x.square().sum((-1,-2))
    evidence = torch.minimum(ref[...,0],dry-ref[...,1])/dry.clamp_min(balls.EPS)
    t = ((evidence-LOW)/(HIGH-LOW)).clamp(0.,1.)
    return MAX_EXTRA*t*t*(3.-2.*t)


def project(x,p,q,w,fraction):
    """Project q onto two balls in the stereo norm weighted by w.

    The ball centered at zero gains extra squared radius. The ball about x
    stays fixed. Where both limits bind the plane of intersection moves by
    extra / (2 * norm(x)) toward x. Clamp squared radii for roundoff and
    for the unused circle when one ball contains the other.
    """
    def inner(t,u):
        return ((w*t)*u).sum((-1,-2),keepdim=True)

    def power(t):
        return inner(t,t)

    original,solo = power(p),power(p-x)
    extra = original*fraction
    budget = original+extra
    zero = balls.radial(q,power(q),budget)
    r = q-x
    dry = q+(balls.radial(r,power(r),solo)-r)
    length = power(x).clamp_min(balls.EPS)
    position = (inner(p,x)+.5*extra)/length
    center = x*position
    transverse = q-x*(inner(q,x)/length)
    radius = (power(p-center)+extra*(1.-position)).clamp_min(0.)
    circle = center+balls.radial(transverse,power(transverse),radius)
    alternate = torch.where(power(dry)<=budget,dry,circle)
    return torch.where(power(zero-x)<=solo,zero,alternate)


def protect(dry,original,candidate,weight,arm):
    """Verify the two unweighted limits after tapering each completed output."""
    if arm=="local":
        return fixed.protect(dry,original,candidate,weight,True)
    if not torch.jit.is_tracing():
        if (original.ndim!=4 or original.shape[1:3]!=(3,2) or candidate.shape!=original.shape
                or dry.shape!=original[:,0].shape or weight.shape!=(STEP,) or arm not in ARMS
                or min(original.shape)<1 or original.size(-1)%STEP
                or any(t.dtype!=torch.float32 or t.device!=dry.device for t in (dry,original,candidate,weight))):
            raise ValueError("Need one aligned stereo deck, three foregrounds and a block taper")
    p,q = blocks(original),blocks(candidate)
    x = blocks(dry.unsqueeze(1))
    before = balls.energies(p,x)
    fraction = allowance(x,before,arm)
    z = project(x,p,q,weight,fraction[...,None,None])
    y = p+weight*(z-p)
    after = balls.energies(y,x)
    # Convexity charges the tapered point at most the weighted extra energy.
    accept = ((after[...,0]<=(1.+balls.ROUND)*(1.+fraction)*before[...,0])
              & (after[...,1]<=(1.+balls.ROUND)*before[...,1]))
    checked = torch.where(accept[...,None,None],y,p)
    return checked.transpose(2,3).flatten(-2)
