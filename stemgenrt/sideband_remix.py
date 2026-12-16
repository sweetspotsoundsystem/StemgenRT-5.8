"""Joint file-deck transfers with a separate phase-sensitive Drums and Bass correction."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from . import window_spectrum as bank, window_remix as short, sideband_basis as fine

SCHEMA = "sideband-source-remix-v1"
ARMS = fine.ARMS
H,RATE,STEP,SIZE,DELAY = short.H,short.RATE,short.STEP,short.SIZE,short.DELAY
STATES = (*short.STATES,"low_history")
SHAPES = (*short.SHAPES,fine.SHAPE)


def specification(arm):
    if arm not in ARMS:
        raise ValueError("Unknown low-frequency comparison")
    spec = short.specification("joint")
    extra = sum(i*o for i,o in fine.DENSE)
    # One real 32 x 32 projection for each of four stereo signals in each bin.
    analysis = fine.BINS*4*2*((2*fine.TIME)**2+4*fine.TIME)
    detection = fine.BINS*4*2*(4+4)
    synthesis = fine.BINS*fine.TIME*4*2*4
    dense = spec["added_dense_macs_per_hop"]+(analysis+detection+synthesis+fine.BINS*fine.TIME*extra)//4
    params = spec["parameters"]+extra+sum(o for _,o in fine.DENSE)
    state = [math.prod(s) for s in SHAPES]
    return spec|dict(schema=SCHEMA,arm=arm,parameters=params,state_floats=state,
                     additional_state_floats=sum(state),added_dense_macs_per_hop=dense,
                     low_bin_count=fine.BINS,balance_limit=fine.CAP,modulation_bins=fine.TIME,
                     frequency_hz=RATE/(STEP*fine.TIME),adaptive=arm!="local",lag_frames=fine.TIME,lag_pairs=4,
                     low_offsets=list(range(-3 if arm=="short" else -fine.CENTER,4)))


def constants(arm):
    return short.constants()|fine.constants(arm)


def inspect_adapter(model,arm):
    spec = specification(arm)
    weights = tuple(zip(short.LAYERS,(short.WIDTH,)*5+(24,),strict=True))
    if (type(model) is not SidebandRemix or model.arm!=arm or len(model.layers)!=len(weights)
            or len(model.low)!=len(fine.DENSE)
            or any(type(l) is not nn.Linear or (l.in_features,l.out_features)!=item or l.bias is None
                   for l,item in zip((*model.layers,*model.low),(*weights,*fine.DENSE),strict=True))
            or any(not torch.equal(getattr(model,k).cpu(),v) for k,v in constants(arm).items())
            or sum(p.numel() for p in model.parameters())!=spec["parameters"]
            or any(p.dtype!=torch.float32 or not torch.isfinite(p).all() for p in model.parameters())):
        raise ValueError("Unexpected sideband transfer")
    return spec


class SidebandRemix(short.WindowRemix):
    """The extra path has access to the common features, never to a previous correction."""
    def __init__(self,arm):
        super().__init__("joint")
        self.arm = arm
        for k,v in fine.constants(arm).items():
            self.register_buffer(k,v,persistent=False)
        self.low = nn.ModuleList(nn.Linear(i,o) for i,o in fine.DENSE)
        nn.init.zeros_(self.low[-1].weight)
        nn.init.zeros_(self.low[-1].bias)

    def initial(self,batch):
        return (*super().initial(batch),self.window.new_zeros(batch,*fine.SHAPE))

    def weights(self,features,past):
        first,near,temporal,merge,wide,out = self.layers
        length = features.size(1)
        x = F.silu(first(features))
        x = x+F.silu(near(short.neighborhood(x,(-1,0,1))))
        history = torch.cat([past,x],1)
        center = history[:,6:6+length]
        context = torch.cat([history[:,i:i+length] for i in range(3,10)],-1)
        joint = F.silu(temporal(context))
        dense = F.silu(merge(torch.cat([center,joint],-1)))+center
        dense = dense+F.silu(wide(short.neighborhood(dense,(-9,-3,0,3,9))))
        return short.LIMIT*torch.tanh(out(dense)),history[:,length:].contiguous(),dense

    def render(self,dry,stems,state,*,export=False):
        if not export:
            if len(state)!=len(SHAPES):
                raise ValueError("Need full sideband history")
            short.validate(dry,stems,state[:-1])
            if (state[-1].shape!=(dry.size(0),*fine.SHAPE) or state[-1].dtype!=torch.float32
                    or state[-1].device!=dry.device):
                raise ValueError("Invalid low-bin history")
        samples,carrier,context,prior_gate,tail,low = state
        n = dry.size(-1)//STEP
        full = torch.cat((samples,torch.cat((stems,dry.unsqueeze(1)),dim=1)),-1)
        recent = full[:,:4,:,3*STEP:]
        if export:
            frames = torch.stack([recent[...,i*STEP:i*STEP+SIZE] for i in range(n)],dim=-2)
        else:
            frames = recent.unfold(-1,SIZE,STEP)
        z = short.fft(frames*self.window,export).permute(0,3,4,1,2,5)
        features,gate = bank.analyze(z,self.coordinates,self.pairs,True)
        w,next_context,shared = self.weights(features,context)
        pending = torch.cat((carrier,z),dim=1)
        allowance = torch.cat((prior_gate,gate),dim=1)
        center,scale = pending[:,:n],allowance[:,:n]
        residual = bank.transfer(center,w,scale)
        sub,shift,next_low = fine.split(z,low,self.basis,self.lag,self.arm,export)
        cues,presence = fine.analyze(sub,center,shift,self.offset)
        weights = fine.coefficients(cues,shared,self.low)
        residual = fine.add(residual,fine.move(sub,weights,presence,scale))
        correction,overlap = bank.synthesize(short.inverse(residual,export)*(self.window/1.5),tail)
        delayed = full[...,:n*STEP]
        drums,bass,vocals = (delayed[:,:3]+correction).unbind(1)
        other = delayed[:,4]-((drums+bass)+vocals)
        result = torch.stack((drums,bass,vocals,other),dim=1)
        return result,(full[...,n*STEP:].contiguous(),pending[:,n:].contiguous(),next_context,
                       allowance[:,n:].contiguous(),overlap,next_low)
