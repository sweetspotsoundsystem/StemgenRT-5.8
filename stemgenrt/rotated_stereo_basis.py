"""Fuse native separations from invertible stereo bases in physical left/right coordinates."""
import math

import numpy as np
import torch

from . import bounded_residual_vocals as bounds, checkpoint, drum_conditioned_bass as cascade, dual_bound_bass
from . import stereo_symmetry_cascade as symmetry, stereo_wiener as stems
from .peer_readout_training import read,sha

SCHEMA="rotated-stereo-basis-v1"
ARMS=("mid_side","rotation_pair")
CONTROL="polarity_control"
STRENGTHS=(0.,.25,.5,.75,1.)
VIEWS={"mid_side":("mid_side",),"rotation_pair":("positive","negative")}


def transform(wave,operation,*,inverse=False):
    if wave.dtype!=torch.float32 or wave.shape[-2]!=2:raise ValueError("Expected stereo float32 samples")
    if operation=="identity":return wave
    if operation=="polarity":return -wave
    left,right=wave.double().unbind(-2)
    if operation=="mid_side":
        scale=math.sqrt(.5)
        out=((left+right)*scale,(left-right)*scale)
    elif operation in ("positive","negative"):
        angle=math.pi/8*(1 if operation=="positive" else -1)*(-1 if inverse else 1)
        co,si=math.cos(angle),math.sin(angle)
        out=(co*left-si*right,si*left+co*right)
    else:raise ValueError("Unknown stereo basis")
    return torch.stack(out,-2).float()


def original_polarity(p,device):
    ref=p["polarity_control"]
    if sha(ref["plan"])!=ref["plan_sha256"]:raise ValueError("Changed polarity control plan")
    upstream=read(ref["plan"])
    if upstream["peers"]!=p["peers"] or upstream["teacher"]!=p["teacher"]:raise ValueError("Mismatched polarity reference")
    return symmetry.load_weights(upstream,ref["checkpoint"],ref["checkpoint_sha256"],ref["plan_sha256"],device)["polarity"].item()


def bounded(mix,base,proposal):
    x=mix[:,None].expand_as(base).reshape(-1,2,mix.shape[-1])
    return dual_bound_bass.project(x,base.reshape_as(x),proposal.reshape_as(x),bounds.BOUND_DB).reshape_as(base)


def endpoint(mix,base,views,arm):
    lifted=[views[k] for k in VIEWS[arm]]
    source=lifted[0] if len(lifted)==1 else (.5*(lifted[0].double()+lifted[1].double())).float()
    return bounded(mix,base,source)


def apply(mix,base,end,weights):
    w=weights.to(device=base.device,dtype=torch.float64).reshape(1,3,1,1)
    proposed=(base.double()+w*(end.double()-base.double())).float()
    proposed=torch.where(w==0,base,torch.where(w==1,end,proposed))
    return bounded(mix,base,proposed)


@torch.inference_mode()
def blocks(peers,mix,device,bass_gain,arms=ARMS,*,control=False):
    if not arms or not set(arms)<=set(ARMS):raise ValueError("Unknown rotated ensemble")
    ops=["identity",*(view for arm in arms for view in VIEWS[arm])]
    if control:ops.append("polarity")
    members={}
    for op in ops:
        wave=transform(mix,op)
        first,d,v,dirs=cascade.outputs(peers,wave,device)
        b=first+bass_gain*dirs["second_pass"]
        members[op]=(d,b,v)
        if op=="identity":original=first
        del dirs,first,d,b,v,wave
    for left in range(0,mix.shape[-1],cascade.BLOCK):
        sl=slice(left,left+cascade.BLOCK);m=mix[...,sl].to(device)
        group={op:transform(torch.stack([x[...,sl].to(device) for x in signals],1),op,inverse=True) for op,signals in members.items()}
        base=group["identity"]
        ends={a:endpoint(m,base,group,a) for a in arms}
        yield left,m,original[...,sl].to(device),base,ends,group.get("polarity")


def load_weights(p,path,digest,plan_sha,device):
    if sha(path)!=digest:raise ValueError("Changed stereo basis checkpoint")
    state=torch.load(path,map_location="cpu",weights_only=True);w=state["weights"]
    if (p["schema"]!=SCHEMA or state["schema"]!=SCHEMA or state["plan_sha256"]!=plan_sha or state["peers"]!=p["peers"]
            or state["teacher"]!=p["teacher"] or state["control"]!=p["polarity_control"] or state["device"]!="cuda:0"
            or tuple(w)!=ARMS or checkpoint.state_sha256(w)!=state["state_sha256"]
            or any(x.shape!=(3,) or x.dtype!=torch.float64 or any(n not in STRENGTHS for n in x.tolist()) for x in w.values())):
        raise ValueError("Invalid stereo basis gains or pretrained sources")
    return {k:v.to(device) for k,v in w.items()}


@torch.inference_mode()
def render(peers,mix,device,gain,arm,weights):
    out=torch.empty(len(mix),4,2,mix.shape[-1],dtype=torch.float32)
    for left,m,_,base,ends,_ in blocks(peers,mix,device,gain,(arm,)):
        three=apply(m,base,ends[arm],weights)
        stems.certify(m,base,three)
        out[...,left:left+m.shape[-1]]=stems.complete(m,three).cpu()
    return out


class RotatedBasisSession:
    """Run independent states of a single two-pass graph for each registered input basis."""
    def __init__(self,session,info,arm,weights):
        if (arm not in ARMS or info.get("arm")!="second_pass" or info.get("graph_alignment_samples")!=256
                or info.get("sample_rate")!=44100 or info.get("hop_samples")!=128):
            raise ValueError("Mismatched two-pass graph or stereo basis")
        self.weights=torch.as_tensor(weights,dtype=torch.float64).clone()
        if self.weights.shape!=(3,) or any(n not in STRENGTHS for n in self.weights.tolist()):
            raise ValueError("Invalid rotated basis strengths")
        self.arm,self.session,self.contract=arm,session,info["interface"]
        self.operations=("identity",*VIEWS[arm])
        self.reset()

    def reset(self):
        self.states={op:[np.zeros(s,np.float32) for s in self.contract["input_shapes"][2:]] for op in self.operations}
        self.physical=[None,None]

    @torch.inference_mode()
    def step(self,chunk,valid):
        if chunk.shape!=(1,2,128) or chunk.dtype!=np.float32 or not isinstance(valid,(int,np.integer)) or not 0<=valid<=128:
            raise ValueError("Expected a float32 stereo hop and valid count")
        wave=chunk.copy();wave[...,valid:]=0
        fields,states={},{}
        for op in self.operations:
            view=transform(torch.from_numpy(wave),op).numpy()
            values=[view,np.array([valid],np.float32),*self.states[op]]
            result,*states[op]=self.session.run(None,dict(zip(self.contract["input_names"],values,strict=True)))
            fields[op]=transform(torch.from_numpy(result[:,:3]),op,inverse=True)
        physical=self.physical[0];out=np.zeros((1,4,2,128),np.float32)
        if physical is not None and physical[1]:
            delayed,n=physical
            m=torch.from_numpy(delayed[...,:n]);views={k:v[...,:n] for k,v in fields.items()}
            base=views["identity"]
            y=apply(m,base,endpoint(m,base,views,self.arm),self.weights)
            stems.certify(m,base,y)
            out[...,:n]=stems.complete(m,y).numpy()
        self.physical=[self.physical[1],(wave,valid)];self.states=states
        return out
