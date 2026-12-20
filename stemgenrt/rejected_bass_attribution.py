"""Attribute part of the existing rejected Bass waveform to Drums using causal source estimates."""
import itertools
import math

import torch
from torch import nn
from torch.nn import functional as F

from . import checkpoint, drum_conditioned_bass as cascade
from .peer_readout_training import sha

SCHEMA = "rejected-bass-attribution-v1"
ARMS = ("constant", "projected")
HOP, WINDOW = 128, 16


def empty_state(wave):
    return wave.new_zeros((len(wave),5,WINDOW)),wave.new_zeros((len(wave),2))


def fade(device):
    return (.5-.5*torch.cos(torch.arange(HOP,device=device,dtype=torch.float64)*math.pi/(HOP-1))).float()


def features(drums,other,rejected,state,transition):
    """Use the last 16 completed hops to predict the two components of the rejected signal."""
    d,o,r=(v.double().reshape(v.shape[0],2,-1,HOP) for v in (drums,other,rejected))
    obs=torch.stack((d*d,o*o,d*o,d*r,o*r),1).mean((2,4)).float()
    history,last=state
    points=torch.cat((history,obs),-1)
    prefix=F.pad(points.double().cumsum(-1),(1,0))
    moments=(prefix[...,WINDOW:-1]-prefix[...,:-WINDOW-1])/WINDOW
    dd,oo,do,dr,ore=moments.unbind(1)
    penalty=.02*(dd+oo).clamp_min(0)+1e-8
    a=dd.clamp_min(0)+penalty
    c=oo.clamp_min(0)+penalty
    det=(a*c-do.square()).clamp_min(1e-24)
    beta=torch.stack(((c*dr-do*ore)/det,(a*ore-do*dr)/det),1).float()
    previous=torch.cat((last[...,None],beta[...,:-1]),-1)
    coeff=previous[...,None]+(beta-previous)[...,None]*transition
    power=r.square().sum((1,3),keepdim=True)
    def component(wave,gain):
        signal=wave*gain[:,None]
        norm=signal.square().sum((1,3),keepdim=True)
        scale=(power/norm.clamp_min(1e-30)).clamp(0,1).sqrt()
        return (signal*scale).float().reshape_as(rejected)
    fd=component(d,coeff[:,0])
    fo=component(o,coeff[:,1])
    return torch.stack((rejected,fd,fo),2),(points[...,-WINDOW:].contiguous(),beta[...,-1].contiguous())


def blocks(drums,other,rejected,device):
    state=empty_state(drums[...,:HOP].to(device))
    crossfade=fade(device)
    for left in range(0,drums.shape[-1],cascade.BLOCK):
        n=min(cascade.BLOCK,drums.shape[-1]-left)
        args=[F.pad(v[...,left:left+n].to(device),(0,(-n)%HOP)) for v in (drums,other,rejected)]
        basis,state=features(*args,state,crossfade)
        yield left,basis[...,:n]


def allocate(mix,drums,bass,vocals,basis,weights):
    shift=(basis*weights.to(basis.dtype).reshape(1,1,3,1)).sum(2)
    drums=drums+shift
    return torch.stack((drums,bass,vocals,mix-((drums+bass)+vocals)),1)


def solve(gram,rhs,dimensions,*,lower=-1.):
    if (gram.device.type!="cuda" or rhs.device!=gram.device or gram.dtype!=torch.float64
            or rhs.dtype!=torch.float64 or gram.shape!=(3,3) or rhs.shape!=(3,) or dimensions not in (1,3) or lower not in (-1.,0.)):
        raise ValueError("Fit attribution on CUDA with a registered float64 quadratic")
    if not torch.isfinite(gram).all() or not torch.isfinite(rhs).all():
        raise ArithmeticError("Nonfinite attribution moments")
    h=((gram+gram.T)*.5)[:dimensions,:dimensions]
    g=rhs[:dimensions]
    diag=h.diag().clamp_min(0)
    h=h+torch.diag(.001*(diag+.0001*diag.mean().clamp_min(1e-15)))
    best=torch.zeros_like(g)
    cost=h.new_zeros(())
    for flags in itertools.product((0,-1,1),repeat=dimensions):
        free=[i for i,t in enumerate(flags) if t==0]
        candidate=g.new_tensor([lower if flag<0 else flag for flag in flags])
        if free:
            fi=torch.tensor(free,device=g.device)
            scale=(g-h@candidate).index_select(0,fi)
            candidate[fi]=torch.linalg.solve(h.index_select(0,fi).index_select(1,fi),scale)
        if ((candidate<lower-1e-10)|(candidate>1+1e-10)).any():
            continue
        candidate=candidate.clamp(lower,1)
        score=candidate@h@candidate-2*(g@candidate)
        if score<cost:
            best,cost=candidate,score
    return F.pad(best,(0,3-dimensions))


def load_weights(p,path,digest,plan_sha,device):
    if sha(path)!=digest:
        raise ValueError("Changed attribution calibration")
    data=torch.load(path,map_location="cpu",weights_only=True)
    weights=data["weights"]
    if (p["schema"]!=SCHEMA or data["schema"]!=SCHEMA or data["plan_sha256"]!=plan_sha or data["peers"]!=p["peers"]
            or data["teacher"]!=p["teacher"] or data["device"]!="cuda:0" or tuple(weights)!=ARMS
            or checkpoint.state_sha256(weights)!=data["state_sha256"] or any(v.shape!=(3,) or v.dtype!=torch.float64 or not (v.abs()<=1).all() for v in weights.values())
            or torch.count_nonzero(weights["constant"][1:])):
        raise ValueError("Invalid attribution calibration or parent")
    return {a:w.to(device) for a,w in weights.items()}


@torch.inference_mode()
def signals(peers,mix,device,gain):
    original,drums,vocals,dirs=cascade.outputs(peers,mix,device)
    bass=original+gain*dirs["second_pass"]
    return original,drums,bass,vocals,mix-((drums+bass)+vocals)


@torch.inference_mode()
def render(peers,mix,device,gain,weights):
    first,drums,bass,vocals,other=signals(peers,mix,device,gain)
    outputs=torch.empty((len(mix),4,2,mix.shape[-1]),dtype=torch.float32)
    for left,basis in blocks(drums,other,first-bass,device):
        sl=slice(left,left+basis.shape[-1])
        outputs[...,sl]=allocate(*(v[...,sl].to(device) for v in (mix,drums,bass,vocals)),basis,weights).cpu()
    return outputs


class AttributionStreaming(nn.Module):
    """Extend the established hop graph while using its already-aligned pending first Bass."""
    def __init__(self,core,weights,arm):
        super().__init__()
        if core.arm!="second_pass" or arm not in ARMS:
            raise ValueError("Attribution requires the established two-pass core")
        self.core=core
        self.arm=arm
        self.register_buffer("weights",weights.detach().cpu().float())
        self.register_buffer("transition",fade("cpu"))
        self.contract={key:list(values) for key,values in core.contract.items()}
        self.extra=0 if arm=="constant" else 2
        names=["attribution_moments","attribution_coefficients"][:self.extra]
        shapes=[[1,5,WINDOW],[1,2]][:self.extra]
        self.contract["state_names"]+=names
        self.contract["input_names"]+=names
        self.contract["input_shapes"]+=shapes
        self.contract["output_names"]+=["next_"+name for name in names]
        self.contract["output_shapes"]+=shapes

    def initial_state(self):
        base=self.core.initial_state()
        return (*base,*((self.weights.new_zeros((1,5,WINDOW)),self.weights.new_zeros((1,2))) if self.extra else ()))

    def forward(self,audio_chunk,valid_samples,*state):
        core_state=state[:-2] if self.extra else state
        mixed,*updates=self.core(audio_chunk,valid_samples,*core_state)
        physical,_,first,_=core_state[self.core.delay_state+3].unbind(1)
        drums,bass,vocals,other=mixed.unbind(1)
        rejected=first-bass
        if self.extra:
            basis,additional=features(drums,other,rejected,state[-2:],self.transition)
            out=allocate(physical,drums,bass,vocals,basis,self.weights)
        else:
            drums=drums+self.weights[0]*rejected
            out=torch.stack((drums,bass,vocals,physical-((drums+bass)+vocals)),1)
            additional=()
        return (out,*updates,*additional)
