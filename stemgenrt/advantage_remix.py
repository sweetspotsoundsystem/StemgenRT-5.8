"""Decide how far to follow each proposed correction on a finished stereo block."""
import torch
from torch import nn

from . import window_remix as base, correction_advantage as limit, window_spectrum as bank

SCHEMA = "advantage-source-remix-v1"
ARMS = limit.ARMS
H,RATE,STEP,SIZE,DELAY = base.H,base.RATE,base.STEP,base.SIZE,base.DELAY
STATES,SHAPES = base.STATES,base.SHAPES


def constants():
    return base.constants()|dict(taper=limit.taper())


def specification(arm):
    if arm not in ARMS:
        raise ValueError("Unknown energy limit")
    design = base.specification("joint")
    learned = arm=="joint"
    dense = (limit.INPUTS+3)*limit.HIDDEN
    params = dense+limit.HIDDEN+3
    return design|dict(schema=SCHEMA,arm=arm,solo_bound=arm=="local",silence_bound=arm=="local",
                       bound_block=STEP,edge_samples=limit.EDGE,power_roundoff_db=limit.ROUND_DB,
                       constrained_foregrounds=3,decision_parameters=params,
                       parameters=design["parameters"]+params,
                       playback_parameters=design["parameters"]+(params if learned else 0),
                       added_dense_macs_per_hop=design["added_dense_macs_per_hop"]+(dense//4 if learned else 0),
                       max_displacement={"local":0.,"blend":.2,"joint":limit.MAX_STEP}[arm],
                       evidence_range=[limit.MIN_SHARE,limit.FULL_SHARE] if arm!="local" else [])


def check_head(model):
    layers = model.readout
    return (type(layers) is nn.Sequential and len(layers)==3
            and type(layers[0]) is nn.Linear and type(layers[2]) is nn.Linear
            and type(layers[1]) is nn.SiLU and not layers[1].inplace
            and (layers[0].in_features,layers[0].out_features)==(limit.INPUTS,limit.HIDDEN)
            and (layers[2].in_features,layers[2].out_features)==(limit.HIDDEN,3)
            and all(p.dtype==torch.float32 and torch.isfinite(p).all() for p in layers.parameters()))


def inspect_adapter(model,arm):
    spec = specification(arm)
    if (type(model) is not AdvantageRemix or model.arm!=arm
            or not check_head(model)
            or sum(p.numel() for p in model.parameters())!=spec["parameters"]
            or model.taper.dtype!=torch.float32 or not torch.equal(model.taper.cpu(),limit.taper())
            or base.inspect_adapter(model.deck,"joint")!=base.specification("joint")):
        raise ValueError("Expected a centered file model with the specified limit")
    return spec


class AdvantageRemix(nn.Module):
    """Use the release and each completed proposal at the same point in deck time."""
    def __init__(self,arm):
        super().__init__()
        specification(arm)
        self.arm = arm
        self.deck = base.WindowRemix("joint")
        self.readout = limit.head()
        self.register_buffer("taper",limit.taper(),persistent=False)

    @property
    def layers(self):
        return self.deck.layers

    def initial(self,batch):
        return self.deck.initial(batch)

    def calculate(self,dry,stems,state,*,export=False,training=False):
        # Preserve the shared analysis and expose the proposed complex transfers.
        if not export:
            base.validate(dry,stems,state)
        samples,carrier,context,prior_gate,tail = state
        b,n = dry.size(0),dry.size(-1)//STEP
        active = torch.cat((stems,dry.unsqueeze(1)),dim=1)
        full = torch.cat((samples,active),-1)
        recent = full[:,:4,:,3*STEP:]
        if export:
            frames = torch.stack([recent[...,i*STEP:i*STEP+SIZE] for i in range(n)],dim=-2)
        else:
            frames = recent.unfold(-1,SIZE,STEP)
        z = base.fft(frames*self.deck.window,export).permute(0,3,4,1,2,5)
        features,gate = bank.analyze(z,self.deck.coordinates,self.deck.pairs,True)
        w,next_context = self.deck.weights(features,context)
        pending = torch.cat((carrier,z),dim=1)
        allowance = torch.cat((prior_gate,gate),dim=1)
        residual = bank.transfer(pending[:,:n],w,allowance[:,:n])
        correction,overlap = bank.synthesize(base.inverse(residual,export)*(self.deck.window/1.5),tail)
        delayed = full[...,:n*STEP]
        original,reference = delayed[:,:3],delayed[:,4]
        trial = original+correction
        result,aux = limit.limit(reference,original,trial,self.taper,w,self.readout,self.arm,training)
        d,b,v = result.unbind(1)
        after = (full[...,n*STEP:].contiguous(),pending[:,n:].contiguous(),next_context,
                 allowance[:,n:].contiguous(),overlap)
        return torch.stack((d,b,v,reference-((d+b)+v)),dim=1),after,aux

    def render(self,dry,stems,state,*,export=False):
        result,after,_ = self.calculate(dry,stems,state,export=export)
        return result,after

    def forward(self,dry,stems,*state):
        return self.render(dry,stems,state or self.initial(dry.size(0)))
