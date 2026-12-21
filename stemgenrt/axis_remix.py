"""Centered file model with tied or independent mid and side transfers."""
import torch
from torch import nn
from torch.nn import functional as F

from . import window_remix as base, window_spectrum as bank
from . import stereo_axes as axes, stem_projection as limit

SCHEMA = "axis-source-remix-v1"
ARMS = ("local","joint","split")
H,RATE,STEP,SIZE,DELAY = base.H,base.RATE,base.STEP,base.SIZE,base.DELAY
STATES,SHAPES = base.STATES,base.SHAPES


def constants():
    return base.constants()|dict(taper=limit.taper())


def specification(arm):
    if arm not in ARMS:
        raise ValueError("Unknown stereo transfer")
    design = base.specification("joint")
    extra = base.WIDTH*(axes.CUES+24)
    # Count both heads and the cue map even when a control masks them out.
    return design|dict(schema=SCHEMA,arm=arm,solo_bound=True,silence_bound=True,
                       bound_block=STEP,edge_samples=limit.EDGE,power_roundoff_db=limit.ROUND_DB,
                       constrained_foregrounds=3,extra_power=0.,projection="strict",
                       separate_axes=arm!="local",side_coherence=arm=="joint",
                       cross_axis_transfer=False,side_cues=axes.CUES,
                       parameters=design["parameters"]+extra+24,
                       added_dense_macs_per_hop=design["added_dense_macs_per_hop"]+extra*bank.BANDS//4)


def inspect_adapter(model,arm):
    spec = specification(arm)
    def dense(layer,i,o,bias=True):
        return (type(layer) is nn.Linear and (layer.in_features,layer.out_features)==(i,o)
                and (layer.bias is not None)==bias)
    sizes = zip(base.LAYERS,(base.WIDTH,)*5+(24,),strict=True)
    if (type(model) is not AxisRemix or model.arm!=arm or len(model.layers)!=len(base.LAYERS)
            or any(not dense(layer,i,o) for layer,(i,o) in zip(model.layers,sizes,strict=True))
            or not dense(model.cues,axes.CUES,base.WIDTH,False)
            or not dense(model.side,base.WIDTH,24)
            or any(getattr(model,k).dtype!=v.dtype or not torch.equal(getattr(model,k).cpu(),v)
                   for k,v in constants().items())
            or sum(p.numel() for p in model.parameters())!=spec["parameters"]
            or any(p.dtype!=torch.float32 or not torch.isfinite(p).all() for p in model.parameters())):
        raise ValueError("Unexpected stereo deck model")
    return spec


class AxisRemix(base.WindowRemix):
    """Share context and the final projection across the two stereo axes."""
    def __init__(self,arm):
        specification(arm)
        super().__init__("joint")
        self.arm = arm
        self.cues = nn.Linear(axes.CUES,base.WIDTH,bias=False)
        self.side = nn.Linear(base.WIDTH,24)
        nn.init.zeros_(self.side.weight)
        nn.init.zeros_(self.side.bias)
        self.register_buffer("taper",limit.taper(),persistent=False)

    def coefficients(self,features,stereo,past):
        first,near,temporal,merge,wide,out = self.layers
        length = features.size(1)
        # Keep every parameter on the training graph for exact optimizer replays.
        cues = self.cues(stereo)
        x = F.silu(first(features)+(cues if self.arm=="joint" else 0.*cues))
        x = x+F.silu(near(base.neighborhood(x,(-1,0,1))))
        history = torch.cat([past,x],1)
        center = history[:,6:6+length]
        context = torch.cat([history[:,i:i+length] for i in range(3,10)],-1)
        joint = F.silu(temporal(context))
        dense = F.silu(merge(torch.cat([center,joint],-1)))+center
        dense = dense+F.silu(wide(base.neighborhood(dense,(-9,-3,0,3,9))))
        mid = base.LIMIT*torch.tanh(out(dense))
        side = base.LIMIT*torch.tanh(self.side(dense))
        return mid,side,history[:,length:].contiguous()

    def render(self,dry,stems,state,*,export=False):
        if not export:
            base.validate(dry,stems,state)
        samples,carrier,context,prior_gate,tail = state
        n = dry.size(-1)//STEP
        active = torch.cat((stems,dry.unsqueeze(1)),dim=1)
        full = torch.cat((samples,active),-1)
        recent = full[:,:4,:,3*STEP:]
        if export:
            frames = torch.stack([recent[...,i*STEP:i*STEP+SIZE] for i in range(n)],dim=-2)
        else:
            frames = recent.unfold(-1,SIZE,STEP)
        z = base.fft(frames*self.window,export).permute(0,3,4,1,2,5)
        features,gate = bank.analyze(z,self.coordinates,self.pairs,True)
        mid,side,following = self.coefficients(features,axes.coherence(z,self.pairs),context)
        pending = torch.cat((carrier,z),dim=1)
        allowance = torch.cat((prior_gate,gate),dim=1)
        if self.arm=="local":
            residual = bank.transfer(pending[:,:n],mid+0.*side,allowance[:,:n])
        else:
            residual = axes.transfer(pending[:,:n],mid,side,allowance[:,:n])
        correction,overlap = bank.synthesize(base.inverse(residual,export)*(self.window/1.5),tail)
        delayed = full[...,:n*STEP]
        original,reference = delayed[:,:3],delayed[:,4]
        candidate = original+correction
        d,b,v = limit.protect(reference,original,candidate,self.taper,True).unbind(1)
        result = torch.stack((d,b,v,reference-((d+b)+v)),dim=1)
        return result,(full[...,n*STEP:].contiguous(),pending[:,n:].contiguous(),following,
                       allowance[:,n:].contiguous(),overlap)
