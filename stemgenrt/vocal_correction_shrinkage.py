"""Shrink an already bounded residual vocal correction using causal vocal activity."""
from collections import defaultdict
import itertools
import random

import torch

from . import bounded_residual_vocals as bounds, checkpoint, drum_conditioned_bass as cascade, projected_vocal_expert as projected
from .hopwise_solo_bass import _hops
from .peer_readout_training import read, sha

SCHEMA="vocal-correction-shrinkage-v1"
ARMS=("constant","vocal_activity")
GRID=(0.,.25,.5,.75,1.)
FULL="full_projected"
FROZEN=projected.CONTROL
WINDOW=16


def grid():
    return sorted(itertools.product(GRID, repeat=3),key=lambda x:(abs(x[0]-x[1])+abs(x[1]-x[2]),sum(x),x))


def name(ks):
    return "gain_"+"".join(str(GRID.index(k)) for k in ks)


def passages(original, bands, tracks, seed):
    ids={t["track_id"]:t for t in tracks}
    length=original["warmup_samples"]+original["train_scored_samples"]
    if length!=153600:
        raise ValueError("Unexpected physical training window")
    used=defaultdict(list)
    for row in original["schedule"]:
        used[row["id"]].append(row["offset"])
    for a in bands["fit"]:
        for row in a["clips"]:used[row["id"]].append(row["offset"])
    rng=random.Random(seed);by_artist=defaultdict(list)
    for song in sorted(original["fit"],key=lambda x:x["id"]):
        track=ids[song["id"]];end=track["effective_frames"];left=0
        for right in [*sorted(used[song["id"]]),end]:
            if right-left>=length:
                shift=rng.randrange(((right-left)%length)//128+1)*128
                for at in range(left+shift,right-length+1,length):
                    by_artist[song["root"],song["artist"]].append(dict(id=song["id"],name=song["name"],root=song["root"],offset=at))
            left=max(left,right+length)
    return [dict(root=k[0],artist=k[1],clips=rng.sample(v,6)) for k,v in sorted(by_artist.items()) if len(v)>=6]


def source(p,peers):
    ref=p["projected_reference"]
    if sha(ref["plan"])!=ref["plan_sha256"]:
        raise ValueError("Changed source vocal plan")
    old=read(ref["plan"])
    if any(p[k]!=old[k] for k in ("peers","teacher","bounded_control")):
        raise ValueError("The original projected vocal donor differs")
    return projected.load_donor(old,ref["plan_sha256"],peers,ref["checkpoint"],ref["checkpoint_sha256"],"projected_objective")


def activity(mix,voice,history=None):
    """Return a causal vocal energy fraction per stereo hop and the previous fifteen pairs."""
    m,v=(_hops(x).double() for x in (mix,voice))
    energy=torch.stack((v.square().sum((1,3)),(m-v).square().sum((1,3))),1)
    if history is None:
        history=energy.new_zeros((len(mix),2,WINDOW-1))
    if history.shape!=(mix.shape[0],2,WINDOW-1) or history.dtype!=torch.float64 or history.device!=mix.device:
        raise ValueError("Invalid vocal activity history")
    combined=torch.cat((history,energy),-1)
    total=combined.unfold(-1,WINDOW,1).sum(-1)
    both=total[:,0]+total[:,1]
    return torch.where(both>0,total[:,0]/both.clamp_min(1e-300),0.),combined[...,-(WINDOW-1):].clone()


def estimate(mix,voice,full,fraction,values):
    """Render a batch of knot triples on identical physical audio and enforce float32 feasibility."""
    if (mix.shape!=voice.shape or mix.shape!=full.shape or mix.ndim!=3 or mix.shape[1]!=2
            or any(x.dtype!=torch.float32 or x.device!=mix.device for x in (mix,voice,full))
            or values.ndim!=2 or values.shape[1]!=3 or fraction.shape!=(len(mix),(mix.shape[-1]+127)//128)
            or values.device!=mix.device or fraction.device!=mix.device or not torch.all((values>=0)&(values<=1))):
        raise ValueError("Expected valid knot triples, activity fractions, and matching stereo waves")
    low=(1.-2*fraction).clamp_min(0.);high=(2*fraction-1.).clamp_min(0.)
    alpha=(values[:,0,None,None]*low + values[:,1,None,None]*(1-low-high) + values[:,2,None,None]*high)[:,:,None,:,None]
    m,v,y=(_hops(t).double()[None] for t in (mix,voice,full))
    zero=v.square().sum((2,4),keepdim=True)*bounds.FACTOR
    solo=(v-m).square().sum((2,4),keepdim=True)*bounds.FACTOR
    def feasible(x):
        x=x.double()
        return (x.square().sum((2,4),keepdim=True)<=zero)&((x-m).square().sum((2,4),keepdim=True)<=solo)
    change=y-v
    out=torch.where(alpha==1,y,torch.where(alpha==0,v,v+alpha*change)).float()
    # Both endpoints are feasible. Pull rounding failures toward the established endpoint.
    inward=(v+(alpha*(1.-2.**-18))*change).float()
    out=torch.where(feasible(out),out,torch.where(feasible(inward),inward,v.float()))
    if not torch.all(feasible(out)):raise ArithmeticError("Shrinkage left the two vocal bounds")
    return out.flatten(-2)[...,:mix.shape[-1]]


def load(p,path,digest,plan_sha,device):
    if p["schema"]!=SCHEMA or sha(path)!=digest:raise ValueError("Changed shrinkage checkpoint")
    state=torch.load(path,map_location="cpu",weights_only=True)
    w=state["weights"]
    if (state["schema"]!=SCHEMA or state["plan_sha256"]!=plan_sha or state["source"]!=p["projected_reference"]
            or state["peers"]!=p["peers"] or state["teacher"]!=p["teacher"] or state["device"]!="cuda:0"
            or state["weights_sha256"]!=checkpoint.state_sha256(w) or tuple(w)!=ARMS):
        raise ValueError("Changed shrinkage source or CUDA calibration")
    for a,v in w.items():
        if v.shape!=(3,) or v.dtype!=torch.float64 or tuple(v.tolist()) not in grid() or a=="constant" and len(set(v.tolist()))!=1:
            raise ValueError("Invalid calibrated vocal gain curve")
    return {k:v.to(device) for k,v in w.items()}


@torch.inference_mode()
def signals(peers,mix,device,bass_gain,donor,choices,*,frozen=False):
    donors={FULL:donor}
    if frozen:donors[FROZEN]=peers["vocals"]
    leaves,outputs,cert=projected.waveforms(peers,donors,mix,device,bass_gain,.7)
    voice=leaves[3];full=outputs[FULL]
    labels=list(choices)
    values=torch.stack([choices[a].to(device=device,dtype=torch.float64) for a in labels])
    history=torch.zeros((len(mix),2,WINDOW-1),device=device,dtype=torch.float64)
    for a in labels:
        outputs[a]=torch.empty_like(voice)
        cert[a]=cert[FULL].clone();cert[a][:,2].zero_()
    for at in range(0,mix.shape[-1],cascade.BLOCK):
        sl=slice(at,at+cascade.BLOCK)
        m,v,y=(t[...,sl].to(device) for t in (mix,voice,full))
        fraction,history=activity(m,v,history)
        for i in range(0,len(labels),8):
            block=estimate(m,v,y,fraction,values[i:i+8])
            for a,out in zip(labels[i:i+8],block,strict=True):
                outputs[a][...,sl]=out.cpu()
                cert[a][:,2]=torch.maximum(cert[a][:,2],bounds.bound_ratios(m,v,out))
    return leaves,outputs,cert


@torch.inference_mode()
def render(peers,mix,device,bass_gain,donor,knots):
    (d,_,b,_,_),outputs,_=signals(peers,mix,device,bass_gain,donor,{"output":knots})
    v=outputs["output"]
    return torch.stack((d,b,v,mix-((d+b)+v)),1)


class ShrinkageSession(projected.ProjectedExpertSession):
    """Keep the original trained ONNX donor and apply a separately calibrated host gain."""
    def __init__(self,base,base_info,donor,donor_info,p,plan_sha,path,digest,arm):
        if arm not in ARMS:raise ValueError("Unknown vocal shrinkage arm")
        self.knots=load(p,path,digest,plan_sha,"cpu")[arm]
        ref=p["projected_reference"]
        super().__init__(base,base_info,donor,donor_info,ref["plan_sha256"],ref["checkpoint_sha256"],"projected_objective",.7)

    def reset(self):
        super().reset()
        self.history=torch.zeros((1,2,WINDOW-1),dtype=torch.float64)

    def combine(self,base,delta,wave,valid):
        result=base.copy()
        if valid:
            m=torch.from_numpy(wave[...,:valid]);v=torch.from_numpy(base[:,2,...,:valid])
            full=bounds.project(m,v,torch.from_numpy(delta[:,0,...,:valid]),"nearest_waveform",.7)
            fraction,self.history=activity(m,v,self.history)
            out=estimate(m,v,full,fraction,self.knots[None])[0]
            result[:,2,...,:valid]=out.numpy()
        return result
