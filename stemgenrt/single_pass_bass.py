"""Single-pass causal Bass correction using stereo source bands and recent source levels."""
import math

import torch
from torch.nn import functional as F

from . import checkpoint
from . import drum_conditioned_bass as cascade
from .peer_readout_training import sha

HOP=128
HISTORY=2560
TAPS=192
CUTOFFS=(100,350,1200,4000)
WIDTH=150
BLOCK=8192
ARMS=("supervised","distilled")


def design(mixture,bass,drums,state=None):
    """Return the physical correction features on this block and the next streaming state."""
    if mixture.ndim!=3 or mixture.shape[1]!=2 or bass.shape!=mixture.shape or drums.shape!=mixture.shape:
        raise ValueError("Use aligned stereo mixtures and frozen Bass and Drums estimates")
    if any(x.dtype!=torch.float32 or x.device!=mixture.device for x in (mixture,bass,drums)) or not mixture.shape[-1] or mixture.shape[-1]%HOP:
        raise ValueError("Supply complete float32 hops on one device")
    expected=(len(mixture),3,2,HISTORY)
    if state is None:state=mixture.new_zeros(expected)
    if state.shape!=expected or state.dtype!=mixture.dtype or state.device!=mixture.device:raise ValueError("Invalid source history")
    raw=torch.stack((mixture,bass,drums),1)
    joined=torch.cat((state,raw),-1);m,b,d=joined.unbind(1);back=m-b-d
    src=torch.stack((b,d,back),1)
    taps=torch.arange(TAPS,device=m.device,dtype=torch.float64)
    poles=torch.exp(-2*math.pi*torch.tensor(CUTOFFS,device=m.device,dtype=torch.float64)/44100)
    kernels=poles[:,None]**taps
    kernels=(kernels/kernels.sum(1,keepdim=True)).float().flip((-1,))[:,None]
    low=F.conv1d(F.pad(src.reshape(-1,1,src.shape[-1]),(TAPS-1,0)),kernels).reshape(*src.shape[:-1],4,-1)
    power=lambda x:x.double().square().mean(2).unflatten(-1,(-1,HOP)).mean(-1)
    levels=power(torch.cat((src,m[:,None],(m-b)[:,None],low[:,:2,:,1]),1))
    prefix=F.pad(levels.cumsum(-1),(1,0))
    ends=torch.arange(HISTORY//HOP-1,joined.shape[-1]//HOP,device=m.device)
    rms=((prefix.index_select(-1,ends)-prefix.index_select(-1,ends-16))/16).clamp_min(0).sqrt()
    rb,rd,rr,rm,rx,lb,ld=rms.unbind(1)
    den=rb+rd+rr+.004
    ctx=torch.stack((torch.ones_like(rb),rb/den,rd/den,(lb/(rb+.003)).clamp(0,1),(ld/(rd+.003)).clamp(0,1)),1)
    gate=(((rb/rm.clamp_min(1e-8)-.02)/.08).clamp(0,1)*((rx/rm.clamp_min(1e-8)-.02)/.08).clamp(0,1)*((rm-.002)/.008).clamp(0,1)).float()
    fade=(.5-.5*(torch.arange(HOP,dtype=torch.float64,device=m.device)*math.pi/(HOP-1)).cos()).float()
    def interpolate(values):
        return (values[...,:-1,None]+(values[...,1:]-values[...,:-1])[...,None]*fade).flatten(-2)
    envelope=interpolate(ctx.float())*interpolate(gate)[:,None]
    band=torch.cat((low[...,:1,:],low[...,1:,:]-low[...,:-1,:],src[...,None,:]-low[...,-1:,:]),3)[...,HISTORY:]
    midpoint=(band+band.flip((2,)))*.5
    field=torch.stack((midpoint,band-midpoint),-2)
    # B, channel, (source, filter band, stereo component, context), time
    flat=field.permute(0,2,1,3,4,5).flatten(2,4)
    features=(flat[:,:,:,None]*envelope[:,None,None]).flatten(2,3)
    if features.shape!=(len(mixture),2,WIDTH,mixture.shape[-1]):raise ArithmeticError("Incorrect waveform design")
    return features,joined[...,-HISTORY:].contiguous()


def blocks(mixture,bass,drums,device):
    """Carry real history and pad the final partial hop once."""
    state=None
    for left in range(0,mixture.shape[-1],BLOCK):
        n=min(BLOCK,mixture.shape[-1]-left);pad=(-n)%HOP
        values=[F.pad(x[...,left:left+n].to(device),(0,pad)) for x in (mixture,bass,drums)]
        features,state=design(*values,state)
        yield left,features[...,:n]


def solve(gram,rhs):
    """Fit the two matched ridge objectives on their registered CUDA device."""
    if gram.device.type!="cuda" or rhs.device!=gram.device or gram.dtype!=torch.float64 or rhs.dtype!=torch.float64:
        raise ValueError("Both waveform student fits require CUDA float64")
    if gram.shape!=(WIDTH,WIDTH) or rhs.shape!=(WIDTH,2) or not torch.isfinite(gram).all() or not torch.isfinite(rhs).all():
        raise ValueError("Invalid student sufficient statistics")
    gram=(gram+gram.T)/2
    scale=gram.diag().clamp_min(0)
    reg=.015*(scale+.0001*scale.mean().clamp_min(1e-15))
    return torch.linalg.solve(gram+torch.diag(reg),rhs),reg


def load_weights(p,path,digest,plan_sha,device):
    if sha(path)!=digest:raise ValueError("Wrong one-pass student checksum")
    payload=torch.load(path,map_location="cpu",weights_only=True)
    if (payload["schema"]!="single-pass-conditioned-bass-v1" or payload["plan_sha256"]!=plan_sha or
            payload["training_device"]!="cuda:0" or payload["parents"]!=p["peers"] or payload["teacher"]!=p["teacher"]):
        raise ValueError("The student, teacher or original specialists do not match")
    vals=payload["weights"]
    if tuple(vals)!=ARMS or checkpoint.state_sha256(vals)!=payload["state_sha256"] or any(
            x.shape!=(WIDTH,) or x.dtype!=torch.float64 or not torch.isfinite(x).all() for x in vals.values()):
        raise ValueError("Unusable one-pass coefficients")
    return {k:x.to(device) for k,x in vals.items()}


@torch.inference_mode()
def render(peers,mixture,weights,device,arm):
    if arm not in ARMS:raise ValueError("Choose one registered one-pass arm")
    d=cascade.stream(peers["drums"],mixture,device)
    b=cascade.stream(peers["bass"],mixture,device)
    v=cascade.stream(peers["vocals"],mixture,device)
    corrected=torch.empty_like(b,device="cpu")
    for left,x in blocks(mixture,b,d,device):
        n=x.shape[-1]
        shift=torch.einsum("bcft,f->bct",x,weights[arm].float())
        corrected[...,left:left+n]=b[...,left:left+n]+shift.cpu()
    other=mixture-((d+corrected)+v)
    return torch.stack((d,corrected,v,other),1)
