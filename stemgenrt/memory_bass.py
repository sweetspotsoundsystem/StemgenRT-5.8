"""Use the original Bass and Drums recurrent memories to mix 30 gated physical waveform bands."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from . import checkpoint,drum_conditioned_bass as cascade,single_pass_bass as static
from .peer_readout_training import read,sha

HOP=128
ARMS=("supervised","distilled")
WIDTH=30


class MemoryBassHead(nn.Module):
    def __init__(self,dimensions):
        super().__init__()
        self.dimensions=tuple(dimensions)
        self.encoder=nn.Linear(sum(dimensions)+4,48)
        self.decoder=nn.Linear(48,WIDTH)
        nn.init.zeros_(self.decoder.weight);nn.init.zeros_(self.decoder.bias)

    def forward(self,context):
        return .75*torch.tanh(self.decoder(F.silu(self.encoder(context))))


def context(bass_memory,drum_memory,mixture,bass,drums):
    levels=torch.stack((mixture,bass,drums,mixture-bass-drums),1)
    levels=levels.unflatten(-1,(-1,HOP)).square().mean((2,4)).clamp_min(0).sqrt()
    return torch.cat((F.layer_norm(bass_memory,(bass_memory.shape[-1],)),F.layer_norm(drum_memory,(drum_memory.shape[-1],)),
                      torch.log1p(40*levels).transpose(1,2)),-1)


@torch.inference_mode()
def with_memory(child,waves,device,block=cascade.BLOCK):
    frames=waves.shape[-1];first=waves[...,:HOP].to(device)
    state=child.render(F.pad(first,(0,HOP-first.shape[-1]))).state
    output=torch.empty_like(waves,device="cpu");seq=[]
    for left in range(0,frames,block):
        size=min(block,frames-left);aligned=math.ceil(size/HOP)*HOP
        following=waves[...,left+HOP:left+HOP+aligned].to(device)
        result,memory=child.render(F.pad(following,(0,aligned-following.shape[-1])),state,return_memory=True);state=result.state
        if not torch.equal(result.delayed_mixture[...,:size],waves[...,left:left+size].to(device)) or memory.shape[1]!=aligned//HOP:
            raise ArithmeticError("Source audio and recurrent memory lost their physical hop")
        output[...,left:left+size]=result.deployed[:,0,:,:size].cpu();seq.append(memory.cpu())
    return output,torch.cat(seq,1)


def bands(features):
    blocks=features[...,::5,:].unflatten(-1,(-1,HOP))
    ramp=.5-.5*torch.cos(torch.arange(8,device=features.device,dtype=torch.float64)*math.pi/7)
    taper=F.pad(ramp.float(),(0,HOP-16),value=1)
    return blocks*torch.cat((taper,ramp.flip(0).float()))


def chunks(waves,bass,drums,bmem,dmem,coeff,device):
    for left,features in static.blocks(waves,bass,drums,device):
        n=features.shape[-1];padding=(-n)%HOP
        inputs=[F.pad(x[...,left:left+n].to(device),(0,padding)) for x in (waves,bass,drums)]
        x=F.pad(features,(0,padding));first=left//HOP;last=first+x.shape[-1]//HOP
        memory=context(bmem[:,first:last].to(device),dmem[:,first:last].to(device),*inputs)
        base=inputs[1]+torch.einsum("bcft,f->bct",x,coeff.float())
        yield left,n,base,bands(x),memory


def dynamic(filters,features):
    # Fitted source weights are shared across stereo channels, preserving the mid/side basis.
    return torch.einsum("bhf,bcfht->bcht",filters,features).flatten(-2)


def load_static(plan,device):
    ref=plan["static_student"];previous=read(ref["plan_path"])
    if sha(ref["plan_path"])!=ref["plan_sha256"]:raise ValueError("Changed starting filter")
    return static.load_weights(previous,ref["checkpoint_path"],ref["checkpoint_sha256"],ref["plan_sha256"],device)["distilled"]


def heads_from_checkpoint(plan,path,digest,plan_sha,device):
    if sha(path)!=digest:raise ValueError("The memory readout checkpoint differs")
    saved=torch.load(path,map_location="cpu",weights_only=True)
    if (saved["schema"]!=plan["schema"] or saved["plan_sha256"]!=plan_sha or saved["step"]!=768 or saved["device"]!="cuda:0" or
        saved["parents"]!=plan["peers"] or saved["static_student"]!=plan["static_student"] or saved["teacher"]!=plan["teacher"]):
        raise ValueError("Unexpected memory readout lineage or training state")
    heads=nn.ModuleDict({k:MemoryBassHead(saved["dimensions"]) for k in ARMS})
    if checkpoint.state_sha256(saved["parameters"])!=saved["state_sha256"]:raise ValueError("Changed memory readout tensors")
    heads.load_state_dict(saved["parameters"],strict=True)
    return heads.eval().requires_grad_(False).to(device)


@torch.inference_mode()
def render(peers,mixture,static_weights,head,device):
    b,bm=with_memory(peers["bass"],mixture,device);d,dm=with_memory(peers["drums"],mixture,device);v=cascade.stream(peers["vocals"],mixture,device)
    corrected=torch.empty_like(b)
    for left,n,base,features,memory in chunks(mixture,b,d,bm,dm,static_weights,device):
        corrected[...,left:left+n]=(base+dynamic(head(memory),features))[...,:n].cpu()
    return torch.stack((d,corrected,v,mixture-((d+corrected)+v)),1)
