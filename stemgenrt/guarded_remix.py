"""Correct completed stereo stems with limits on distance to the deck and to silence."""
import torch
from torch import nn

from . import window_remix as base, stem_projection as projection

SCHEMA = "guarded-source-remix-v1"
ARMS = ("local","joint","solo")
H,RATE,STEP,SIZE,DELAY = base.H,base.RATE,base.STEP,base.SIZE,base.DELAY
STATES,SHAPES = base.STATES,base.SHAPES


def specification(arm):
    if arm not in ARMS:
        raise ValueError("Unknown foreground constraint")
    design = base.specification("local" if arm=="local" else "joint")
    return design|dict(schema=SCHEMA,arm=arm,solo_bound=True,silence_bound=arm!="solo",
                       bound_block=STEP,edge_samples=projection.EDGE,
                       power_roundoff_db=projection.ROUND_DB,constrained_foregrounds=3)


def constants():
    return base.constants()|dict(taper=projection.taper())


def inspect_adapter(model,arm):
    spec = specification(arm)
    expected = tuple(zip(base.LAYERS,(base.WIDTH,)*5+(24,),strict=True))
    if (type(model) is not GuardedRemix or model.arm!=arm or len(model.layers)!=len(expected)
            or any(type(l) is not nn.Linear or (l.in_features,l.out_features)!=item or l.bias is None
                   for l,item in zip(model.layers,expected,strict=True))
            or any(getattr(model,k).dtype!=v.dtype or not torch.equal(getattr(model,k).cpu(),v)
                   for k,v in constants().items())
            or sum(p.numel() for p in model.parameters())!=spec["parameters"]
            or any(p.dtype!=torch.float32 or not torch.isfinite(p).all() for p in model.parameters())):
        raise ValueError("Unexpected bounded transfer model")
    return spec


class GuardedRemix(base.WindowRemix):
    """Project the synthesized waveform. All spectral histories remain unconstrained."""
    def __init__(self,arm):
        specification(arm)
        super().__init__("local" if arm=="local" else "joint")
        self.arm = arm
        self.register_buffer("taper",projection.taper(),persistent=False)

    def render(self,dry,stems,state,*,export=False):
        candidate,after = super().render(dry,stems,state,export=export)
        # Read the very same samples as the delayed overlap-add output.
        n = dry.size(-1)
        original = torch.cat((state[0][:,:3],stems[:,:3]),-1)[...,:n]
        reference = torch.cat((state[0][:,4],dry),-1)[...,:n]
        result = projection.protect(reference,original,candidate[:,:3],self.taper,self.arm!="solo")
        d,b,v = result.unbind(1)
        return torch.stack((d,b,v,reference-((d+b)+v)),dim=1),after
