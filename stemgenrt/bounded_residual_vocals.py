"""Recover residual vocals while bounding isolated-voice error and muted-voice output per hop."""
import torch

from . import checkpoint, drum_conditioned_bass as cascade, dual_bound_bass, hopwise_solo_bass, residual_vocal
from .peer_readout_training import sha

SCHEMA = "bounded-residual-vocals-v1"
ARMS = ("along_correction", "nearest_waveform")
STRENGTHS = (0., .15, .35, .7, 1.)
BOUND_DB = .05
FACTOR = 10**(BOUND_DB/10)


def ray_limit(mix, parent, proposal):
    """Take the longest admissible step from parent toward proposal in each stereo hop."""
    hops = hopwise_solo_bass._hops
    m, v, y = (hops(x).double() for x in (mix, parent, proposal))
    delta = y-v
    def inner(a,b):
        return (a*b).sum((1,3), keepdim=True)
    q = inner(delta,delta)
    def limit(error):
        dot = inner(error,delta)
        margin = (FACTOR-1)*inner(error,error)
        radical = (dot.square()+q*margin).sqrt()
        # Rationalize the positive-dot root to retain tiny positive margins.
        result = torch.where(dot>=0, margin/(radical+dot).clamp_min(1e-300),
                            (radical-dot)/q.clamp_min(1e-300))
        return torch.where(q>0,result.clamp(0,1),1.)
    scale = torch.minimum(limit(v),limit(v-m))
    candidate = (v+scale*delta).float()
    def admissible(x):
        x=x.double()
        return (inner(x,x)<=FACTOR*inner(v,v)) & (inner(x-m,x-m)<=FACTOR*inner(v-m,v-m))
    # Preserve both limits after rounding to the actual deployed float32 samples.
    inward = (v+(scale*(1-2.**-18))*delta).float()
    fixed = torch.where(admissible(inward),inward,v.float())
    out = torch.where(admissible(candidate),candidate,fixed)
    return out.flatten(-2)[...,:mix.shape[-1]]


def project(mix, parent, correction, arm, strength, *, refine_roundoff=False):
    if (arm not in ARMS or strength not in STRENGTHS or mix.shape!=parent.shape or mix.shape!=correction.shape
            or mix.ndim!=3 or mix.shape[1]!=2 or mix.shape[-1]==0
            or any(t.device!=mix.device or t.dtype!=torch.float32 for t in (mix,parent,correction))):
        raise ValueError("Invalid bounded vocal arm, strength or stereo waveform")
    if strength==0:
        return parent
    proposal=parent+strength*correction
    if arm=="along_correction":
        return ray_limit(mix,parent,proposal)
    return dual_bound_bass.project(mix,parent,proposal,BOUND_DB,refine_roundoff=refine_roundoff)


def bound_ratios(mix, parent, result):
    m,v,y=(hopwise_solo_bass._hops(t).double() for t in (mix,parent,result))
    energy=lambda x:x.square().sum((1,3))
    before=torch.stack((energy(v),energy(v-m)),1)
    after=torch.stack((energy(y),energy(y-m)),1)
    if torch.any(after>FACTOR*before):
        raise ArithmeticError("A bounded vocal waveform exceeded its per-hop energy limit")
    return torch.where(before>0,after/before.clamp_min(1e-300),0.).amax(-1)


def load_weights(p,path,digest,plan_sha,device):
    if sha(path)!=digest:
        raise ValueError("Changed bounded vocal checkpoint")
    state=torch.load(path,map_location="cpu",weights_only=True)
    weights=state["weights"]
    if (state["schema"]!=p["schema"] or p["schema"]!=SCHEMA or state["plan_sha256"]!=plan_sha
            or state["peers"]!=p["peers"] or state["teacher"]!=p["teacher"] or state["device"]!="cuda:0"
            or state["control"]!=p["mining_control"] or tuple(weights)!=ARMS
            or state["state_sha256"]!=checkpoint.state_sha256(weights)
            or any(w.shape!=() or w.dtype!=torch.float64 or w.item() not in STRENGTHS for w in weights.values())):
        raise ValueError("Invalid bounded vocal strengths or checkpoint lineage")
    return {k:w.to(device) for k,w in weights.items()}


@torch.inference_mode()
def waveforms(peers, mix, device, bass_gain, choices):
    drums, first, bass, vocal, other = residual_vocal.base_signals(peers,mix,device,bass_gain)
    correction = cascade.stream(peers["vocals"],other,device)
    outputs={k:torch.empty_like(vocal) for k in choices}
    certificates={k:torch.zeros(len(mix),2,device=device,dtype=torch.float64)
                  for k,(arm,_) in choices.items() if arm in ARMS}
    for left in range(0,mix.shape[-1],cascade.BLOCK):
        sl=slice(left,left+cascade.BLOCK)
        m,v,x=(t[...,sl].to(device) for t in (mix,vocal,correction))
        for key,(arm,strength) in choices.items():
            if arm==residual_vocal.CONTROL:
                out=v+strength*x
            else:
                out=project(m,v,x,arm,strength)
                certificates[key]=torch.maximum(certificates[key],bound_ratios(m,v,out))
            outputs[key][...,sl]=out.cpu()
    return (drums,first,bass,vocal,{}),outputs,certificates


@torch.inference_mode()
def render(peers, mix, device, bass_gain, arm, strength):
    if arm not in ARMS:
        raise ValueError("Select a bounded vocal arm")
    (d,_,b,_,_),out,_=waveforms(peers,mix,device,bass_gain,{arm:(arm,strength)})
    v=out[arm]
    return torch.stack((d,b,v,mix-((d+b)+v)),1)


class BoundedVocalSession(residual_vocal.ResidualVocalSession):
    """Apply per-hop geometry after the frozen two-pass graph and one standalone vocal child."""
    def __init__(self,base,base_info,child,partition,parent_info,arm,strength):
        if arm not in ARMS or strength not in STRENGTHS:
            raise ValueError("Invalid bounded vocal host selection")
        self.geometry,self.strength=arm,strength
        super().__init__(base,base_info,child,partition,parent_info,"constant",1.)

    def combine(self,base,delta,wave,valid):
        result=base.copy()
        if valid:
            m=torch.from_numpy(wave[...,:valid])
            v=torch.from_numpy(base[:,2,...,:valid])
            y=project(m,v,torch.from_numpy(delta[:,0,...,:valid]),self.geometry,self.strength)
            bound_ratios(m,v,y)
            result[:,2,...,:valid]=y.numpy()
        return result
