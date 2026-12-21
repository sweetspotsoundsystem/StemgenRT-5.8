"""Bounded, causal, frequency- and stereo-dependent blending of the two Bass estimates."""
import math

import torch
from torch.nn import functional as F

from . import checkpoint,drum_conditioned_bass as cascade
from .peer_readout_training import read,sha

ARMS=("bands","context")
CUTS=(90,250,750,2500)
TAPS=512
HOP=128
HISTORY=3072
BLOCK=8192
WIDTH=40


@torch.inference_mode()
def parents(net,mix,device):
    drums=cascade.stream(net["drums"],mix,device);vocals=cascade.stream(net["vocals"],mix,device)
    original,reduced=cascade.stream(net["bass"],torch.cat((mix,mix-drums)),device).split(len(mix))
    return original,drums,vocals,reduced-original,cascade.activity(mix,original,device)


def design(bass,drums,delta,gate,state=None):
    if bass.shape!=drums.shape or bass.shape!=delta.shape or bass.ndim!=3 or bass.shape[1]!=2 or bass.shape[-1]%HOP or bass.dtype!=torch.float32 or gate.shape!=(len(bass),bass.shape[-1]):
        raise ValueError("Use aligned stereo float32 sources and complete physical hops")
    raw=torch.stack((bass,drums,delta),1);b=len(raw)
    if state is None:state=raw.new_zeros((b,3,2,HISTORY))
    if state.shape!=(b,3,2,HISTORY) or state.dtype!=raw.dtype or state.device!=raw.device:raise ValueError("Wrong causal band history")
    joined=torch.cat((state,raw),-1);ticks=torch.arange(TAPS,device=raw.device,dtype=torch.float64)
    filters=torch.exp(-2*math.pi*torch.tensor(CUTS,device=raw.device,dtype=torch.float64)[:,None]*ticks/44100)
    kernels=(filters/filters.sum(1,keepdim=True)).flip((-1,)).float()[:,None]
    low=F.conv1d(F.pad(joined.reshape(-1,1,joined.shape[-1]),(TAPS-1,0)),kernels).reshape(*joined.shape[:-1],4,-1)
    bands=torch.cat((low[...,:1,:],low[...,1:,:]-low[...,:-1,:],joined[...,None,:]-low[...,-1:,:]),3)
    mid=(bands+bands.flip((2,)))*.5
    fields=torch.stack((mid,bands-mid),4).flatten(3,4)
    bs,ds,diff=fields.unbind(1)
    powers=torch.stack((bs.double().square(),ds.double().square(),diff.double().square(),-diff.double()*ds.double()),1).mean(2).unflatten(-1,(-1,HOP)).mean(-1)
    sums=F.pad(powers.cumsum(-1),(1,0));ends=torch.arange(HISTORY//HOP-1,joined.shape[-1]//HOP,device=raw.device)
    measures=(sums.index_select(-1,ends)-sums.index_select(-1,ends-16))/16
    pb,pd,px,cross=measures.unbind(1)
    share=(pd.clamp_min(0)/(pb.clamp_min(0)+pd.clamp_min(0)+1e-6)).clamp(0,1)
    coh=(cross/((pd.clamp_min(0)+1e-8)*(px.clamp_min(0)+1e-8)).sqrt()).clamp(0,1)
    weights=torch.stack(((1-share)*(1-coh),share*(1-coh),(1-share)*coh,share*coh),2).float()
    fade=(.5-.5*torch.cos(torch.arange(HOP,device=raw.device,dtype=torch.float64)*math.pi/(HOP-1))).float()
    interpolated=(weights[...,:-1,None]+(weights[...,1:]-weights[...,:-1])[...,None]*fade).flatten(-2)
    feature=(diff[...,HISTORY:]*gate[:,None,None])[:,:,:,None]*interpolated[:,None]
    return feature.flatten(2,3),joined[...,-HISTORY:].contiguous()


def chunks(bass,drums,delta,gate,device):
    state=None
    for left in range(0,bass.shape[-1],BLOCK):
        n=min(BLOCK,bass.shape[-1]-left);pad=(-n)%HOP
        args=[F.pad(x[...,left:left+n].to(device),(0,pad)) for x in (bass,drums,delta,gate)]
        feature,state=design(*args,state);yield left,feature[...,:n]


def solve(gram,rhs,global_gain):
    if gram.device.type!="cuda" or rhs.device!=gram.device or gram.dtype!=torch.float64 or rhs.dtype!=torch.float64:
        raise ValueError("Estimate the constrained band blends on CUDA in float64")
    if gram.shape!=(len(rhs),len(rhs)) or not 0<=global_gain<=1 or not torch.isfinite(gram).all() or not torch.isfinite(rhs).all():
        raise ValueError("Invalid blend observations")
    h=(gram+gram.T)*.5;diagonal=h.diag().clamp_min(0)
    ridge=.02*(diagonal+.0001*diagonal.mean().clamp_min(1e-15));h=h+torch.diag(ridge)
    scale=h.diag().sqrt().clamp_min(1e-15);a=h/(scale[:,None]*scale[None]);target=rhs/scale
    lipschitz=torch.linalg.eigvalsh(a)[-1].clamp_min(1);lo=-global_gain*scale;hi=(1-global_gain)*scale
    z=torch.zeros_like(rhs);y=z;momentum=1.
    for i in range(8192):
        updated=(y-(a@y-target)/lipschitz).clamp(min=lo,max=hi)
        if i%32==31:
            stationary=(updated-(updated-(a@updated-target)/lipschitz).clamp(min=lo,max=hi)).abs().max()
            if float(stationary)<=2e-10*max(1.,float(target.abs().max())):break
        following=(1+math.sqrt(1+4*momentum*momentum))*.5
        y=updated+((momentum-1)/following)*(updated-z);momentum=following;z=updated
    else:raise ArithmeticError("Box-constrained blend calibration did not converge")
    return (global_gain+updated/scale).clamp(0,1),i+1


def teacher_gain(p,device):
    ref=p["teacher"];old=read(ref["plan_path"])
    if sha(ref["plan_path"])!=ref["plan_sha256"]:raise ValueError("Changed global teacher plan")
    return float(cascade.calibrated(old,ref["checkpoint_path"],ref["checkpoint_sha256"],device,plan_sha256=ref["plan_sha256"])["second_pass"])


def load_weights(p,path,digest,plan_sha,device):
    if sha(path)!=digest:raise ValueError("Changed trained band blends")
    obj=torch.load(path,map_location="cpu",weights_only=True)
    if obj["schema"]!=p["schema"] or obj["plan_sha256"]!=plan_sha or obj["device"]!="cuda:0" or obj["peers"]!=p["peers"] or obj["teacher"]!=p["teacher"]:
        raise ValueError("Mismatched blend checkpoint and parent")
    weights=obj["weights"]
    if checkpoint.state_sha256(weights)!=obj["state_sha256"] or tuple(weights)!=ARMS or any(v.shape!=(40,) or v.dtype!=torch.float64 or not ((v>=0)&(v<=1)).all() for v in weights.values()):
        raise ValueError("Invalid per-band blend weights")
    return {k:v.to(device) for k,v in weights.items()}


@torch.inference_mode()
def render(net,mix,device,gain,weights):
    b,d,v,delta,gate=parents(net,mix,device)
    corrected=torch.empty_like(b)
    for left,features in chunks(b,d,delta,gate,device):
        s=slice(left,left+features.shape[-1]);global_bass=b[...,s]+gain*(gate[:,None,s]*delta[...,s])
        change=torch.einsum("bcft,f->bct",features,(weights-gain).float())
        corrected[...,s]=global_bass+change.cpu()
    return torch.stack((d,corrected,v,mix-((d+corrected)+v)),1)
