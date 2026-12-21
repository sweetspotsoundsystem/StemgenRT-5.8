"""Calibrated Bass re-separation after removing a frozen Drums estimate."""
import math

import torch
from torch.nn import functional as F

from . import checkpoint
from .peer_readout_training import sha

HOP = 128
BLOCK = 1024*HOP
ARMS = ("second_pass","direct","reference_drums")
KINDS = ("ordinary","solo","absent")


@torch.inference_mode()
def stream(child, waves, device, block=BLOCK):
    """Prime and flush the specialist once, returning every physically aligned input sample."""
    if block is None:
        block = BLOCK
    if waves.ndim!=3 or waves.shape[1]!=2 or waves.dtype!=torch.float32 or waves.shape[-1]<1 or block<HOP or block%HOP:
        raise ValueError("Expected nonempty stereo float32 audio and complete streaming blocks")
    frames=waves.shape[-1]
    first=waves[...,:HOP].to(device)
    state=child.render(F.pad(first,(0,HOP-first.shape[-1]))).state
    result=torch.empty(waves.shape,device="cpu",dtype=waves.dtype)
    for start in range(0,frames,block):
        length=min(block,frames-start)
        n=math.ceil(length/HOP)*HOP
        future=waves[...,start+HOP:start+HOP+n].to(device)
        response=child.render(F.pad(future,(0,n-future.shape[-1])),state)
        state=response.state
        if not torch.equal(response.delayed_mixture[...,:length],waves[...,start:start+length].to(device)):
            raise ArithmeticError("The conditioned separator lost physical alignment")
        result[...,start:start+length]=response.deployed[:,0,:,:length].cpu()
    return result


def activity(mixture,bass,device,*,output_device="cpu"):
    """Use the previous 16 hops of physical mixture and estimated Bass, with a one-hop crossfade."""
    frames=mixture.shape[-1];extra=(-frames)%HOP;rows=[]
    for key in ("mixture","bass","remaining"):
        powers=[]
        for start in range(0,frames,BLOCK):
            m=mixture[...,start:start+BLOCK].to(device);b=bass[...,start:start+BLOCK].to(device)
            x=m if key=="mixture" else b if key=="bass" else m-b
            if start+BLOCK>=frames and extra:x=F.pad(x,(0,extra))
            powers.append(x.double().square().reshape(x.shape[0],2,-1,HOP).mean((1,3)))
        power=torch.cat(powers,1)
        prefix=F.pad(power.cumsum(1),(1,0));ends=torch.arange(power.shape[1],device=device)
        mean=(prefix[:,ends]-prefix[:,(ends-16).clamp_min(0)])/16
        # The activity is constant at silence. Keep its backward derivative finite there.
        positive=mean>0
        rows.append(torch.where(positive,torch.where(positive,mean,1.).sqrt(),0.))
    mixture_rms,bass_rms,residual_rms=rows
    den=mixture_rms.clamp_min(1e-8)
    protected=lambda ratio:((ratio-.02)/.08).clamp(0,1)
    current=(protected(bass_rms/den)*protected(residual_rms/den)*((mixture_rms-.002)/.008).clamp(0,1)).float()
    previous=F.pad(current[:,:-1],(1,0))
    fade=(.5-.5*torch.cos(torch.arange(HOP,device=device,dtype=torch.float64)*math.pi/(HOP-1))).float()
    return (previous[...,None]+(current-previous)[...,None]*fade).flatten(1)[:,:frames].to(output_device)


@torch.inference_mode()
def outputs(peers,mixture,device,true_drums=None,*,block=None):
    options = {} if block is None else {"block": block}
    drums=stream(peers["drums"],mixture,device,**options)
    vocals=stream(peers["vocals"],mixture,device,**options)
    views=[mixture,mixture-drums]
    if true_drums is not None:
        if true_drums.shape!=mixture.shape:raise ValueError("Unequal Drums and mixture geometry")
        views.append(mixture-true_drums)
    n=len(mixture);passes=stream(peers["bass"],torch.cat(views),device,**options).split(n)
    bass=passes[0];g=activity(mixture,bass,device)[:,None]
    directions={"second_pass":g*(passes[1]-bass),"direct":-g*drums}
    if true_drums is not None:directions["reference_drums"]=g*(passes[2]-bass)
    return bass,drums,vocals,directions


def limited_gain(linear,quadratic):
    if linear.device.type!="cuda" or quadratic.device!=linear.device or linear.dtype!=torch.float64:
        raise ValueError("Calibrate the Bass readout only on CUDA in float64")
    if not torch.isfinite(linear).all() or not torch.isfinite(quadratic).all() or (quadratic<0).any():
        raise ArithmeticError("Invalid calibration curvature")
    return torch.where(quadratic>1e-30,(-linear/quadratic.clamp_min(1e-30)).clamp(0,1),torch.zeros_like(linear))


def calibrated(plan,path,digest,device,*,plan_sha256,expected_schema="drum-conditioned-bass-v1",expected_arms=ARMS):
    if sha(path)!=digest:raise ValueError("Wrong conditioned-Bass checkpoint digest")
    saved=torch.load(path,map_location="cpu",weights_only=True)
    if (saved["schema"]!=expected_schema or saved["training_device"]!="cuda:0" or
            saved["parents"]!=plan["peers"] or saved["training_runtime"]!=plan["training_runtime"] or
            saved["fit_artists"]!=[x["artist"] for x in plan["fit"]] or saved["plan_sha256"]!=plan_sha256):
        raise ValueError("Changed calibration identity, source model or runtime")
    weights=saved["weights"]
    if tuple(weights)!=tuple(expected_arms) or checkpoint.state_sha256(weights)!=saved["state_sha256"] or any(
            t.shape!=torch.Size([]) or t.dtype!=torch.float64 or not torch.isfinite(t) or not 0<=float(t)<=1 for t in weights.values()):
        raise ValueError("Invalid fitted Bass blend")
    return {name:t.to(device) for name,t in weights.items()}


@torch.inference_mode()
def render(peers,mixture,device,weights,arm="second_pass"):
    """Render the usable four-output cascade using only the recorded stereo mixture."""
    if arm not in ("second_pass","direct"):raise ValueError("The reference-Drums diagnostic requires labelled audio")
    bass,drums,vocals,directions=outputs(peers,mixture,device)
    refined=bass+float(weights[arm])*directions[arm]
    other=mixture-((drums+refined)+vocals)
    return torch.stack((drums,refined,vocals,other),1)
