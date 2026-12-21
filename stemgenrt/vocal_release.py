"""Causal Vocal level-drop evidence and guarded Vocal-to-Other transfers."""
import torch
from torch.nn import functional as F

from . import pair_protection as guard

HOP = guard.HOP
OPTIONS = ("ordinary_full","paired_full","ordinary_drop","paired_drop","level_drop","half_drop")
DETECTOR = dict(recent=8,peak=224,prior_step=8,min_power=1.e-8,lower=.1,upper=.5,opening=.02,ready=.1)
RECENT,PEAK,LAG = DETECTOR["recent"],DETECTOR["peak"],DETECTOR["prior_step"]
KEEP = PEAK+LAG-1


def initial(mix):
    """Initialize once per recording. History is measured in emitted physical hops."""
    return (mix.new_zeros((len(mix),2,RECENT-1),dtype=torch.float64),
            mix.new_zeros((len(mix),KEEP),dtype=torch.float64))


def frames(t):
    return F.pad(t,(0,-t.size(-1)%HOP)).unflatten(-1,(-1,HOP)).transpose(-3,-2)


def energy(v):
    return frames(v).double().square().sum((-2,-1))


def detect(dry, vocal, state=None):
    """Compare the recent Vocal fraction to its peak before the current eight-hop window."""
    previous,past = initial(dry) if state is None else state
    if (previous.shape!=(len(dry),2,RECENT-1) or past.shape!=(len(dry),KEEP)
            or any(v.device!=dry.device or v.dtype!=torch.float64 or not torch.isfinite(v).all()
                   for v in (previous,past))):
        raise ValueError("Incorrect release detector state")
    powers = torch.cat((previous,torch.stack((energy(vocal),energy(dry)),1)),dim=-1)
    voice,total = powers.unfold(-1,RECENT,1).sum(-1).unbind(1)
    den = DETECTOR["min_power"]
    recent = (voice/total.clamp_min(den)).clamp(0.,1.)
    sequence = torch.cat((past,recent),-1)
    peak = sequence[:,:-LAG].unfold(-1,PEAK,1).amax(-1)
    prior = ((peak-DETECTOR["opening"])/(DETECTOR["ready"]-DETECTOR["opening"])).clamp(0.,1.)
    ratio = recent/peak.clamp_min(den)
    scale = ((DETECTOR["upper"]-ratio)/(DETECTOR["upper"]-DETECTOR["lower"])).clamp(0.,1.)
    return prior*scale,(powers[...,-RECENT+1:].clone(),sequence[...,-KEEP:].clone())


def proposal(vocal, candidate, weight, mode):
    """Only half_drop runs without another network. The level control reads paired RMS."""
    if mode not in OPTIONS or (mode!="half_drop" and candidate is None):
        raise ValueError("Unknown mode or missing second Vocal estimate")
    if mode.endswith("_full"):
        return candidate
    if mode=="half_drop":
        candidate = .5*vocal
    elif mode=="level_drop":
        gain = (energy(candidate)/energy(vocal).clamp_min(1.e-20)).clamp(0.,1.).sqrt()
        candidate = (frames(vocal)*gain[...,None,None]).transpose(-3,-2).flatten(-2)[...,:vocal.size(-1)].float()
    amount = weight.repeat_interleave(HOP,-1)[:,:vocal.size(-1)]
    return (vocal.double()+amount[:,None]*(candidate.double()-vocal.double())).float()


def protect(mix, fixed, vocal, requested):
    """Run the projection in the true Vocal/Other coordinates. Fixed is the original Drums plus Bass."""
    if (mix.ndim!=3 or mix.size(1)!=2 or mix.size(-1)<1 or any(
            v.shape!=mix.shape or v.device!=mix.device or v.dtype!=torch.float32 or not torch.isfinite(v).all()
            for v in (mix,fixed,vocal,requested))):
        raise ValueError("Need aligned finite float32 stereo waveforms")
    w = F.pad(guard.taper(mix),(0,-mix.size(-1)%HOP)).unflatten(-1,(-1,HOP)).unsqueeze(-2)
    x,r,v,y = (frames(t) for t in (mix,fixed,vocal,requested))
    other = x-(r+v)
    move = guard.transfer(x.double(),v.double(),other.double(),y.double()-v.double(),w,"intersection")
    updated = (v.double()+move).float()
    original = torch.stack((v,other),1)
    result = torch.stack((updated,x-(r+updated)),1)
    final = guard.return_certified(result,original,x[:,None])
    if not guard.safe(final,original,x[:,None]).all():
        raise ArithmeticError("Unprotected output")
    pair = final.transpose(-2,-3).flatten(-2)[...,:mix.size(-1)]
    if not torch.equal(pair[:,1],mix-(fixed+pair[:,0])):
        raise ArithmeticError("Incorrect residual")
    return pair


def render(dry, fixed, vocal, candidate, mode, state=None):
    """Call on complete aligned blocks. Supply only valid samples in the terminal block."""
    if candidate is not None and (candidate.shape!=vocal.shape or candidate.device!=dry.device
            or candidate.dtype!=torch.float32 or not torch.isfinite(candidate).all()):
        raise ValueError("Invalid second estimate")
    weight,state = detect(dry,vocal,state)
    raw = proposal(vocal,candidate,weight,mode)
    return protect(dry,fixed,vocal,raw),state
