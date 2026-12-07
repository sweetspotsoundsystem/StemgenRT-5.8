"""Causal stereo Wiener refinement of the four existing source images, at the original hop alignment."""
import math

import numpy as np
import torch
from torch.nn import functional as F

from . import bounded_residual_vocals as bounds, checkpoint, dual_bound_bass, residual_vocal
from .peer_readout_training import sha

SCHEMA="causal-stereo-wiener-v1"
ARMS=("power","spatial")
STRENGTHS=(0.,.25,.5,1.)
HOP,FFT,PAST=128,1024,16
HISTORY=FFT-HOP
BLOCK=128*HOP


def analysis_window(device):
    window=torch.ones(FFT,device=device)
    angles=torch.arange(1,HISTORY+1,dtype=torch.float64,device=device)*(math.pi/HISTORY)
    window[:HISTORY]=(.5-.5*angles.cos()).float()
    return window


def changes(waves,state,window,arms=ARMS):
    """Consume [batch, mixture plus four stems, stereo, samples] and emit aligned changes."""
    if (waves.ndim!=4 or waves.shape[1:3]!=(5,2) or waves.shape[-1]==0 or waves.shape[-1]%HOP
            or waves.dtype!=torch.float32 or not arms or not set(arms)<=set(ARMS)):
        raise ValueError("Wiener analysis requires complete float32 stereo hops and known arms")
    count=waves.shape[0]
    if state is None:
        raw=waves.new_zeros(count,5,2,HISTORY)
        prior=torch.zeros(count,4,4,PAST,FFT//2+1,dtype=torch.float64,device=waves.device)
    else:
        raw,prior=state
    if (raw.shape!=(count,5,2,HISTORY) or prior.shape!=(count,4,4,PAST,FFT//2+1)
            or raw.dtype!=waves.dtype or prior.dtype!=torch.float64 or raw.device!=waves.device or prior.device!=waves.device):
        raise ValueError("Invalid Wiener analysis or covariance history")
    joined=torch.cat((raw,waves),-1)
    frames=joined.unfold(-1,FFT,HOP)*window
    spectra=torch.fft.rfft(frames,dim=-1)
    mix=spectra[:,0].to(torch.complex128)
    source=spectra[:,1:].to(torch.complex128)
    left,right=source.unbind(2)
    cross=left*right.conj()
    left_power=left.real.square()+left.imag.square()
    right_power=right.real.square()+right.imag.square()
    power=left_power+right_power
    share=power/power.sum(1,keepdim=True).clamp_min(1e-300)
    history=prior
    estimates={}
    if "power" in arms:
        estimates["power"]=share[:,:,None]*mix[:,None]
    if "spatial" in arms:
        observations=torch.stack((left_power,right_power,cross.real,cross.imag),2)
        carried=torch.cat((prior,observations),3)
        # The preceding 16 physical hops determine the source image's stereo geometry.
        stats=carried[:,:,:,:-1].unfold(3,PAST,1).sum(-1)
        ll,rr,re,im=stats.unbind(2)
        trace=ll+rr
        den=trace.clamp_min(1e-300)
        ls=share*(.9*torch.where(trace>0,ll/den,.5)+.05)
        rs=share*(.9*torch.where(trace>0,rr/den,.5)+.05)
        cs=share*.9*torch.complex(re,im)/den
        a,b,c=ls.sum(1),rs.sum(1),cs.sum(1)
        det=a*b-(c.real.square()+c.imag.square())
        safe=torch.where(det>0,det,1.)
        x,y=mix.unbind(1)
        u=(b*x-c*y)/safe
        v=(a*y-c.conj()*x)/safe
        estimates["spatial"]=torch.stack((ls*u[:,None]+cs*v[:,None],cs.conj()*u[:,None]+rs*v[:,None]),2)
        history=carried[:,:,:,-PAST:].contiguous()
    out={}
    for arm,estimate in estimates.items():
        delta=(estimate[:,:3]-source[:,:3]).to(torch.complex64)
        out[arm]=torch.fft.irfft(delta,n=FFT,dim=-1)[...,-HOP:].reshape(count,3,2,-1)
    return out,(joined[...,-HISTORY:].contiguous(),history)


def project(mix,base,delta,strength):
    if strength not in STRENGTHS or base.shape!=delta.shape or base.shape!=(len(mix),3,2,mix.shape[-1]):
        raise ValueError("Unregistered Wiener blend or source geometry")
    if strength==0.:
        return base
    x=mix[:,None].expand_as(base).reshape(-1,2,mix.shape[-1])
    v=base.reshape_as(x)
    proposal=v+strength*delta.reshape_as(x)
    return dual_bound_bass.project(x,v,proposal,bounds.BOUND_DB).reshape_as(base)


def certify(mix,base,altered):
    expanded=mix[:,None].expand_as(base).reshape(-1,2,mix.shape[-1])
    return bounds.bound_ratios(expanded,base.reshape_as(expanded),altered.reshape_as(expanded)).reshape(len(mix),3,2)


@torch.inference_mode()
def blocks(peers,mix,device,bass_gain,arms=ARMS):
    d,first,b,v,o=residual_vocal.base_signals(peers,mix,device,bass_gain)
    window=analysis_window(device);state=None
    for start in range(0,mix.shape[-1],BLOCK):
        sl=slice(start,start+BLOCK)
        waves=torch.stack([s[...,sl] for s in (mix,d,b,v,o)],1).to(device)
        n=waves.shape[-1]
        dirs,state=changes(F.pad(waves,(0,(-n)%HOP)),state,window,arms)
        yield start,waves[:,0],first[...,sl].to(device),waves[:,1:4],{a:c[...,:n] for a,c in dirs.items()}


def complete(mix,three):
    d,b,v=three.unbind(1)
    return torch.cat((three,(mix-((d+b)+v))[:,None]),1)


def load_weights(p,path,digest,plan_sha,device):
    if sha(path)!=digest:raise ValueError("Changed stereo Wiener checkpoint")
    state=torch.load(path,map_location="cpu",weights_only=True);weights=state["weights"]
    if (p["schema"]!=SCHEMA or state["schema"]!=SCHEMA or state["plan_sha256"]!=plan_sha
            or state["peers"]!=p["peers"] or state["teacher"]!=p["teacher"] or state["device"]!="cuda:0"
            or tuple(weights)!=ARMS or checkpoint.state_sha256(weights)!=state["state_sha256"]
            or any(w.shape!=() or w.dtype!=torch.float64 or w.item() not in STRENGTHS for w in weights.values())):
        raise ValueError("Invalid stereo Wiener fit or source identities")
    return {k:w.to(device) for k,w in weights.items()}


@torch.inference_mode()
def render(peers,mix,device,bass_gain,arm,strength):
    if arm not in ARMS or strength not in STRENGTHS:raise ValueError("Unknown stereo Wiener model")
    out=torch.empty(len(mix),4,2,mix.shape[-1],dtype=torch.float32)
    for left,m,_,base,delta in blocks(peers,mix,device,bass_gain,(arm,)):
        pred=project(m,base,delta[arm],strength)
        certify(m,base,pred)
        out[...,left:left+m.shape[-1]]=complete(m,pred).cpu()
    return out


class StereoWienerSession:
    """Use one established two-pass graph and process its aligned physical stereo hop."""
    def __init__(self,session,info,arm,strength):
        if (info.get("arm")!="second_pass" or info.get("graph_alignment_samples")!=256
                or info.get("hop_samples")!=HOP or info.get("sample_rate")!=44100 or arm not in ARMS or strength not in STRENGTHS):
            raise ValueError("Mismatched stereo Wiener host or source graph")
        self.session,self.interface,self.arm,self.strength=session,info["interface"],arm,strength
        self.window=analysis_window("cpu")
        self.reset()

    def reset(self):
        self.graph_state=[np.zeros(s,np.float32) for s in self.interface["input_shapes"][2:]]
        self.physical=[None,None]
        self.covariance_state=None

    @torch.inference_mode()
    def step(self,chunk,valid):
        if chunk.shape!=(1,2,HOP) or chunk.dtype!=np.float32 or not isinstance(valid,(int,np.integer)) or not 0<=valid<=HOP:
            raise ValueError("Expected a stereo hop and valid sample count")
        current=chunk.copy();current[...,valid:]=0
        feeds=[current,np.array([valid],np.float32),*self.graph_state]
        stems,*graph_state=self.session.run(None,dict(zip(self.interface["input_names"],feeds,strict=True)))
        ready=self.physical[0]
        output=np.zeros((1,4,2,HOP),np.float32)
        if ready is not None:
            delayed,n=ready
            base=torch.from_numpy(stems.copy())
            base[...,n:]=0
            m=torch.from_numpy(delayed)
            dirs,self.covariance_state=changes(torch.cat((m[:,None],base),1),self.covariance_state,self.window,(self.arm,))
            if n:
                live=base[:,:3,...,:n];wave=m[...,:n]
                pred=project(wave,live,dirs[self.arm][...,:n],self.strength)
                certify(wave,live,pred)
                output[...,:n]=complete(wave,pred).numpy()
        self.graph_state=graph_state
        self.physical=[self.physical[1],(current,valid)]
        return output
