"""Route a strict Bass projection using causal evidence that the input is an isolated source."""
import math

import torch
from torch.nn import functional as F

from . import checkpoint, drum_conditioned_bass as cascade, hopwise_solo_bass as single
from .bandwise_drum_blend import teacher_gain
from .peer_readout_training import read, sha

SCHEMA = "solo-evidence-routing-v1"
ARMS = ("ratio","discriminant")
KINDS = ("original","solo","quiet_backing","absent")
WINDOWS = (1,16,128)
DIM = 15


def evidence(m,b,d,v,state=None):
    """Trailing log RMS ratios and activity for each physical stereo output hop."""
    if m.ndim!=3 or m.shape[1]!=2 or m.shape[-1]<1 or any(x.shape!=m.shape or x.dtype!=torch.float32 or x.device!=m.device for x in (m,b,d,v)):
        raise ValueError("Expected aligned stereo float32 model estimates")
    n=m.shape[-1];pad=(-n)%cascade.HOP
    waves=torch.stack((m,m-b,d,v,m-((d+b)+v),b),1)
    sums=F.pad(waves.double(),(0,pad)).unflatten(-1,(-1,cascade.HOP)).square().sum((2,4))
    counts=sums.new_full((len(m),1,sums.shape[-1]),2*cascade.HOP)
    counts[...,-1]-=2*pad
    current=torch.cat((sums,counts),1)
    if state is None:state=sums.new_zeros((len(m),7,max(WINDOWS)-1))
    if state.shape!=(len(m),7,max(WINDOWS)-1) or state.dtype!=torch.float64 or state.device!=m.device:
        raise ValueError("Unexpected causal evidence history")
    joined=torch.cat((state,current),-1)
    cumulative=F.pad(joined.cumsum(-1),(1,0))
    ends=torch.arange(max(WINDOWS),joined.shape[-1]+1,device=m.device)
    features=[]
    for width in WINDOWS:
        total=cumulative[...,ends]-cumulative[...,ends-width]
        power=total[:,:6].clamp_min(0)/total[:,6:].clamp_min(1.)
        features.append((.5*torch.log10((power[:,1:]+1e-8)/(power[:,:1]+1e-8))).clamp(-4,1))
        if width==16:active=power[:,0]>=.003**2
    return torch.cat(features,1).transpose(1,2).contiguous(),active,joined[...,-127:].contiguous()


def score(features,weights,arm):
    if features.shape[-1]!=DIM:raise ValueError("Unexpected evidence width")
    if arm=="ratio":return -features[...,10:13].amax(-1)
    if arm=="discriminant":return features@weights["linear"]+weights["bias"]
    raise ValueError("Unknown solo detector")


def routing(features,weights,previous=None,*,arms=ARMS):
    """Interpolate each calibrated routing decision over the current physical hop."""
    gate={}
    for arm in arms:
        lo,hi=weights[arm+"_thresholds"].unbind()
        t=((score(features,weights,arm)-lo)/(hi-lo).clamp_min(1e-8)).clamp(0,1)
        gate[arm]=(t.square()*(3-2*t)).float()
    fade=(.5-.5*torch.cos(torch.arange(cascade.HOP,dtype=torch.float64,device=features.device)*math.pi/(cascade.HOP-1))).float()
    output={}
    for arm,q in gate.items():
        first=q.new_zeros((len(q),1)) if previous is None else previous[arm]
        old=torch.cat((first,q[:,:-1]),1)
        output[arm]=(old[...,None]+(q-old)[...,None]*fade).flatten(1)
    return output,{k:v[:,-1:].contiguous() for k,v in gate.items()}


def strict_strength(p,device):
    ref=p["single_ball"];prior=read(ref["plan_path"])
    if sha(ref["plan_path"])!=ref["plan_sha256"] or prior["teacher"]!=p["teacher"] or prior["peers"]!=p["peers"]:
        raise ValueError("Changed strict Bass fallback")
    return float(single.load_weights(prior,ref["checkpoint_path"],ref["checkpoint_sha256"],ref["plan_sha256"],device)["strict"])


def load_weights(p,path,digest,plan_sha,device):
    if sha(path)!=digest:raise ValueError("Changed Bass router checkpoint")
    doc=torch.load(path,map_location="cpu",weights_only=True)
    if (p["schema"]!=SCHEMA or doc["schema"]!=SCHEMA or doc["device"]!="cuda:0" or doc["plan_sha256"]!=plan_sha
            or doc["peers"]!=p["peers"] or doc["teacher"]!=p["teacher"] or doc["single_ball"]!=p["single_ball"]):
        raise ValueError("Wrong Bass router lineage")
    weights=doc["weights"]
    shapes={"linear":(DIM,),"bias":(),"ratio_thresholds":(2,),"discriminant_thresholds":(2,)}
    if (set(weights)!=set(shapes) or checkpoint.state_sha256(weights)!=doc["state_sha256"]
            or any(x.shape!=shapes[k] or x.dtype!=torch.float64 or not torch.isfinite(x).all() for k,x in weights.items())
            or any(weights[k+"_thresholds"][0]>weights[k+"_thresholds"][1] for k in ARMS)):
        raise ValueError("Invalid solo-evidence parameters")
    return {k:v.to(device) for k,v in weights.items()}


@torch.inference_mode()
def blocks(peers,mix,device,gain,strength,weights,*,arms=ARMS):
    bass,drums,vocals,directions=cascade.outputs(peers,mix,device)
    state=last=None
    for left in range(0,mix.shape[-1],cascade.BLOCK):
        sl=slice(left,left+cascade.BLOCK)
        m,b,d,v,delta=[x[...,sl].to(device) for x in (mix,bass,drums,vocals,directions["second_pass"])]
        features,active,state=evidence(m,b,d,v,state)
        gate,last=routing(features,weights,last,arms=arms)
        gate={k:w[...,:m.shape[-1]] for k,w in gate.items()}
        move=gain*delta;teacher=b+move
        strict=single.project(m,b,b+strength*move,0.)
        predictions={"parent":b,"teacher":teacher,"strict":strict}
        for arm in arms:predictions[arm]=teacher+gate[arm][:,None]*(strict-teacher)
        yield left,m,d,v,predictions,gate,active


@torch.inference_mode()
def render(peers,mix,p,weights,arm,device):
    if arm not in ARMS:raise ValueError("Select a registered solo-evidence router")
    result=mix.new_empty((len(mix),4,2,mix.shape[-1]),device="cpu")
    for left,m,d,v,pred,_,_ in blocks(peers,mix,device,teacher_gain(p,device),strict_strength(p,device),weights):
        bs=pred[arm]
        result[...,left:left+m.shape[-1]]=torch.stack((d,bs,v,m-((d+bs)+v)),1).cpu()
    return result
