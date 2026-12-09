"""Bound Bass energy and distance to the physical input simultaneously on each stereo hop."""
import torch

from . import drum_conditioned_bass as cascade, hopwise_solo_bass as single
from .peer_readout_training import read, sha

SCHEMA = "dual-bass-error-bounds-v1"
RADII_DB = single.RADII_DB
STRENGTHS = single.STRENGTHS
BOUNDS_MUTE = True
ARMS = tuple(RADII_DB)


def project(mix, parent, proposal, radius_db, *, refine_roundoff=False):
    if (mix.ndim!=3 or mix.shape[1]!=2 or mix.shape[-1]<1 or mix.shape!=parent.shape or mix.shape!=proposal.shape
            or any(x.dtype!=torch.float32 or x.device!=mix.device for x in (mix,parent,proposal)) or radius_db not in RADII_DB.values()):
        raise ValueError("Expected matching physical stereo float32 tensors and a registered radius")
    m,b,y = (single._hops(x).double() for x in (mix,parent,proposal))
    def inner(v,w):
        return (v*w).sum((1,3),keepdim=True)
    def divide(a,b):
        return a/torch.where(b>0,b,torch.ones_like(b))
    factor = 10**(radius_db/10)
    zero_limit = factor*inner(b,b)
    mix_limit = factor*inner(b-m,b-m)
    def feasible(v):
        return (inner(v,v)<=zero_limit)&(inner(v-m,v-m)<=mix_limit)

    # Test each one-ball projection. If neither is feasible, both surfaces are active.
    origin_projection = y*divide(zero_limit,inner(y,y)).clamp(0,1).sqrt()
    offset = y-m
    mix_projection = m+offset*divide(mix_limit,inner(offset,offset)).clamp(0,1).sqrt()
    distance = inner(m,m).sqrt()
    axis = divide(m,distance)
    height = factor*inner(b,axis)+(1-factor)*distance*.5
    radius = zero_limit.sqrt()
    radial = ((radius-height)*(radius+height)).clamp_min(0).sqrt()
    perpendicular = y-inner(y,axis)*axis
    alternative = b-inner(b,axis)*axis
    length = inner(perpendicular,perpendicular).sqrt()
    direction = torch.where(length>0,divide(perpendicular,length),
                            divide(alternative,inner(alternative,alternative).sqrt()))
    intersection = height*axis+radial*direction
    nearest = torch.where(inner(mix_projection,mix_projection)<=zero_limit,mix_projection,intersection)
    nearest = torch.where(inner(origin_projection-m,origin_projection-m)<=mix_limit,origin_projection,nearest)
    nearest = torch.where(distance==0,origin_projection,nearest)
    nearest = torch.where(feasible(y),y,nearest)

    # A point on the line of centres with equal relative margin in the two balls.
    center = m*divide(radius,radius+mix_limit.sqrt())
    rounded = nearest.float()
    one_step = torch.nextafter(rounded,center.float())
    interior = (nearest+(center-nearest)*(2.**-18)).float()
    rounded_ok = feasible(rounded.double())
    step_ok = feasible(one_step.double())
    interior_ok = feasible(interior.double())
    fallback = b.float()
    if refine_roundoff and not torch.all(rounded_ok | step_ok | interior_ok):
        # The anchor is representable and meets both bounds. Keep the last admissible
        # FP32 point as we approach the continuous projection along that segment.
        low, high = torch.zeros_like(zero_limit), torch.ones_like(zero_limit)
        change = nearest-b
        for _ in range(18):
            mid = (low+high)*.5
            candidate = (b + mid*change).float()
            accept = feasible(candidate.double())
            fallback = torch.where(accept, candidate, fallback)
            low = torch.where(accept, mid, low)
            high = torch.where(accept, high, mid)
    fixed = torch.where(interior_ok, interior, fallback)
    fixed = torch.where(step_ok, one_step, fixed)
    out = torch.where(rounded_ok, rounded, fixed)
    return out.flatten(-2)[...,:mix.shape[-1]]


def load_weights(p,path,digest,plan_sha,device):
    return single.load_weights(p,path,digest,plan_sha,device,expected_schema=SCHEMA)


def controls(p,device):
    ref = p["single_ball"]
    prior = read(ref["plan_path"])
    if sha(ref["plan_path"])!=ref["plan_sha256"] or prior["teacher"]!=p["teacher"] or prior["peers"]!=p["peers"]:
        raise ValueError("Changed single-ball controls")
    weights = single.load_weights(prior,ref["checkpoint_path"],ref["checkpoint_sha256"],ref["plan_sha256"],device)
    return {"single_"+arm:(arm,float(w)) for arm,w in weights.items()}


@torch.inference_mode()
def render(peers,mix,gain,strength,arm,device):
    return single.render(peers,mix,gain,strength,arm,device,projector=project)


if __name__=="__main__":
    import sys
    from .hopwise_solo_training import main
    main(projection=sys.modules[__name__])
