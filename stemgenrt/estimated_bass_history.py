"""Suppress an estimated Bass history and replay an identical continuation.

The marker is given. The intervention reads the first 4,096 input samples
after it before changing any output. Every changed sample is later than the
observed prefix. This module provides the signal operations for an offline
experiment, with no detector trained on the marked examples.
"""
import math

import torch
from torch.nn import functional as F

from . import recurrent_history_data as cfg

CUT,END,HOP = cfg.CUT,cfg.SWAP,cfg.HOP
OBSERVE = cfg.COMMON-HOP
KEEP = cfg.WINDOWS[-1][1]
EDGE = 2*HOP
FLOOR = 1.e-6
NAMES = ("ordinary","estimated","level","global_only","scaled_history","silent_history",
         "always","unblended","oracle_half","oracle")
CONDITIONS = ("stop","quiet","natural")


def stereo(x,frames):
    if (x.shape!=(2,frames) or x.dtype!=torch.float32 or not torch.isfinite(x).all()):
        raise ValueError("Expected a complete finite stereo signal")
    return x


def energy(x):
    return float(x.double().square().sum())


def rise(count,device):
    return .5-.5*torch.cos(torch.arange(1,count+1,dtype=torch.float64,device=device)*(math.pi/count))


def weight(before,after):
    """A quarter-amplitude continuation receives the full half blend."""
    if (not math.isfinite(before) or not math.isfinite(after) or min(before,after)<0.):
        raise ValueError("Invalid activity")
    if before < 2*OBSERVE*FLOOR:
        return 0.
    return max(0.,min(.5,.75-math.sqrt(after/before)))


def prefixes(dry,prediction):
    """The Bass specialist emits the previous hop. Never use an unobserved output."""
    x = stereo(dry,END)
    if stereo(prediction,END).device!=x.device:
        raise ValueError("Different playback devices")
    predicted = prediction[:,HOP:]
    stop = CUT-cfg.CROSSFADE
    before = energy(predicted[:,stop-OBSERVE:stop])
    after = energy(predicted[:,CUT:])
    gate = weight(before,after)
    unscaled = x[:,:stop]-predicted[:,:stop]
    power = energy(x[:,:stop])
    scale = min(1.,math.sqrt(energy(unscaled)/power)) if power else 1.
    ramp = rise(cfg.CROSSFADE,x.device)
    def join(earlier):
        audio = x.clone()
        audio[:,:stop] = earlier[:,:stop]
        audio[:,stop:CUT] = (earlier[:,stop:]*(1.-ramp)+x[:,stop:CUT]*ramp).float()
        if not torch.equal(audio[:,CUT:],x[:,CUT:]):
            raise ArithmeticError("Disagreement after the marker")
        return stereo(audio,END)
    versions = dict(estimated=join(x[:,:CUT]-predicted[:,:CUT]),
                    scaled_history=join((x[:,:CUT].double()*scale).float()),
                    silent_history=join(torch.zeros_like(x[:,:CUT])))
    return versions,dict(before=before,after=after,gate=gate,scale=scale)


def transition(device):
    # The first and last scored samples must be bit-identical to ordinary playback.
    slope = .5-.5*torch.cos(torch.arange(EDGE,dtype=torch.float64,device=device)*(math.pi/(EDGE-1)))
    slope[0],slope[-1] = 0.,1.
    curve = torch.ones(KEEP,device=device,dtype=torch.float64)
    curve[:EDGE] = slope
    curve[-EDGE:] = slope.flip(0)
    return curve


def match_level(original,candidate):
    """Match the new estimate's stereo RMS per output hop, keeping the old direction."""
    a = stereo(original,KEEP)
    b = stereo(candidate,KEEP)
    def blocks(y):
        return F.pad(y.double(),(0,(-KEEP)%HOP)).reshape(2,-1,HOP)
    old,new = blocks(a),blocks(b)
    p,q = (y.square().sum((0,2)) for y in (old,new))
    safe = torch.where(p>0,p,torch.ones_like(p))
    gain = torch.sqrt(q/safe)
    out = (old*gain[None,:,None]).reshape(2,-1)[:,:KEEP].float()
    gaps = int(((p==0)&(q>0)).sum())
    check = blocks(out).square().sum((0,2))
    if not torch.allclose(check[p>0],q[p>0],atol=1.e-24,rtol=4.e-7):
        raise ArithmeticError("The level control failed")
    return out,gaps


def blend(original,alternate,gate):
    """The candidate sees only the ordinary and estimated-history renders."""
    base = stereo(original,KEEP)
    if stereo(alternate,KEEP).device!=base.device or not 0.<=gate<=.5:
        raise ValueError("Invalid blend")
    if not gate:
        return base
    taper = transition(base.device)*gate
    return (base.double()+(alternate.double()-base)*taper).float()


def combine(original,replayed,gate):
    """Apply a single coefficient to both channels without changing Drums or Vocals."""
    names = {"estimated","global_only","scaled_history","silent_history","oracle"}
    if set(replayed)!=names or not 0.<=gate<=.5:
        raise ValueError("Missing comparison or incorrect mixing coefficient")
    base = stereo(original,KEEP)
    if any(stereo(x,KEEP).device!=base.device for x in replayed.values()):
        raise ValueError("Incompatible playback devices")
    def midpoint(other):
        return (.5*(base.double()+other)).float()
    result = {"ordinary":base,"estimated":blend(base,replayed["estimated"],gate)}
    result["level"],unmatched = match_level(base,result["estimated"])
    for k in ("global_only","scaled_history","silent_history"):
        result[k] = blend(base,replayed[k],gate)
    result["always"] = midpoint(replayed["estimated"])
    result["unblended"] = replayed["estimated"]
    result["oracle_half"] = midpoint(replayed["oracle"])
    result["oracle"] = replayed["oracle"]
    if tuple(result)!=NAMES:
        raise ArithmeticError("Changed controls")
    for k,x in result.items():
        stereo(x,KEEP)
        if k in ("estimated","level","global_only","scaled_history","silent_history") and gate==0 and not torch.equal(base,x):
            raise ArithmeticError("A closed gate changed the estimate")
    return result,unmatched
