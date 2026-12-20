"""Protect Bass content inside the estimated Drums before a conditioned Bass pass."""
import math

import torch
from torch.nn import functional as F

from . import bandwise_drum_blend as bands, checkpoint, drum_conditioned_bass as cascade
from .peer_readout_training import sha

SCHEMA="bass-protected-drum-subtraction-v1"
ARMS=("donor","downstream")
GRID=(0.,.25,.5,.75,1.)
HOP=128
HISTORY=37*HOP
BLOCK=256*HOP


def projection(bass,drums,state=None):
    if (bass.shape!=drums.shape or bass.ndim!=3 or bass.shape[1]!=2 or bass.shape[-1]%HOP or bass.shape[-1]==0
            or bass.dtype!=torch.float32 or bass.dtype!=drums.dtype or bass.device!=drums.device):
        raise ValueError("Use aligned stereo float32 Bass and Drums in complete physical hops")
    sources=torch.stack((bass,drums),1)
    if state is None:state=sources.new_zeros((*sources.shape[:-1],HISTORY))
    if state.shape!=(*sources.shape[:-1],HISTORY) or state.device!=bass.device or state.dtype!=bass.dtype:raise ValueError("Invalid donor projection state")
    joined=torch.cat((state,sources),-1)
    ticks=torch.arange(bands.TAPS,device=bass.device,dtype=torch.float64)
    freq=torch.tensor(bands.CUTS,device=bass.device,dtype=torch.float64)
    weights=torch.exp((-2*math.pi/44100)*freq[:,None]*ticks)
    filters=(weights/weights.sum(1,keepdim=True)).flip((1,)).float()[:,None]
    low=F.conv1d(F.pad(joined.reshape(-1,1,joined.shape[-1]),(bands.TAPS-1,0)),filters).reshape(*joined.shape[:-1],4,-1)
    parts=torch.cat((low[...,:1,:],low[...,1:,:]-low[...,:-1,:],joined[...,None,:]-low[...,-1:,:]),3)
    mid=(parts+parts.flip((2,)))*.5
    b,d=torch.stack((mid,parts-mid),4).flatten(3,4).unbind(1)
    b64,d64=b.double(),d.double()
    powers=torch.stack((b64.square(),b64*d64,d64.square()),1).mean(2).unflatten(-1,(-1,HOP)).mean(-1)
    prefix=F.pad(powers.cumsum(-1),(1,0));ends=torch.arange(HISTORY//HOP-1,powers.shape[-1],device=bass.device)
    pb,cross,pd=((prefix[...,ends]-prefix[...,ends-32])/32).unbind(1)
    noise=1e-7+1e-5*torch.maximum(pb,pd).clamp(0,1)
    gain=(cross/(pb.clamp_min(0)+noise)).clamp(0,1).float()
    fade=(.5-.5*torch.cos(torch.arange(HOP,device=bass.device,dtype=torch.float64)*math.pi/(HOP-1))).float()
    smooth=(gain[...,:-1,None]+(gain[...,1:]-gain[...,:-1])[...,None]*fade).flatten(-2)
    correction=(b[...,HISTORY:]*smooth[:,None]).sum(2)
    return correction,joined[...,-HISTORY:].contiguous()


def protected_wave(bass,drums,device):
    result=torch.empty_like(bass,device="cpu");state=None
    for left in range(0,bass.shape[-1],BLOCK):
        right=min(left+BLOCK,bass.shape[-1]);extra=(-(right-left))%HOP
        x,y=[F.pad(v[...,left:right].to(device),(0,extra)) for v in (bass,drums)]
        block,state=projection(x,y,state);result[...,left:right]=block[...,:right-left].cpu()
    return result


def material(peers,mix,device,blend):
    b,d,v,delta,gate=bands.parents(peers,mix,device)
    teacher=b+blend*(gate[:,None]*delta)
    return b,d,v,gate,teacher,protected_wave(b,d,device)


def estimate(bass_child,mix,bass,drums,gate,teacher,protected,q,blend,device):
    if not 0<=q<=1:raise ValueError("Donor protection strength must lie in [0,1]")
    if q==0:return teacher
    second=cascade.stream(bass_child,(mix-drums)+q*protected,device)
    return bass+blend*(gate[:,None]*(second-bass))


def load_weights(p,path,digest,plan_sha,device):
    if sha(path)!=digest:raise ValueError("Changed donor protection checkpoint")
    saved=torch.load(path,map_location="cpu",weights_only=True)
    if (saved["schema"]!=SCHEMA or p["schema"]!=SCHEMA or saved["device"]!="cuda:0" or saved["plan_sha256"]!=plan_sha or
            saved["teacher"]!=p["teacher"] or saved["peers"]!=p["peers"]):raise ValueError("Unexpected donor protection lineage")
    weights=saved["weights"]
    if (tuple(weights)!=ARMS or checkpoint.state_sha256(weights)!=saved["state_sha256"] or
            any(w.dtype!=torch.float64 or w.shape!=() or not 0<=float(w)<=1 for w in weights.values()) or float(weights["downstream"]) not in GRID):
        raise ValueError("Invalid donor strength")
    return {key:w.to(device) for key,w in weights.items()}


@torch.inference_mode()
def render(peers,mix,device,blend,q):
    b,d,v,g,t,protection=material(peers,mix,device,blend)
    chosen=estimate(peers["bass"],mix,b,d,g,t,protection,float(q),blend,device)
    return torch.stack((d,chosen,v,mix-((d+chosen)+v)),1)
