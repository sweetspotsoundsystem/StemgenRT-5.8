"""Use the same centered deck for two fader penalties and a strict control."""
import torch
from torch import nn

from . import window_remix as base, foreground_ceiling as limit

SCHEMA = "huber-source-remix-v1"
ARMS = ("local","joint","log")
H,RATE,STEP,SIZE,DELAY = base.H,base.RATE,base.STEP,base.SIZE,base.DELAY
STATES,SHAPES = base.STATES,base.SHAPES


def constants():
    return base.constants()|dict(taper=limit.taper())


def specification(arm):
    if arm not in ARMS:
        raise ValueError("Unknown fader experiment")
    design = base.specification("joint")
    return design|dict(schema=SCHEMA,arm=arm,solo_bound=True,silence_bound=arm=="local",
                       bound_block=STEP,edge_samples=limit.EDGE,power_roundoff_db=limit.ROUND_DB,
                       constrained_foregrounds=3,extra_power=0. if arm=="local" else limit.MAX_EXTRA,
                       projection="local" if arm=="local" else "uniform")


def inspect_adapter(model,arm):
    spec = specification(arm)
    if (type(model) is not HuberRemix or model.arm!=arm
            or sum(p.numel() for p in model.parameters())!=spec["parameters"]
            or model.taper.dtype!=torch.float32 or not torch.equal(model.taper.cpu(),limit.taper())
            or base.inspect_adapter(model.deck,"joint")!=base.specification("joint")):
        raise ValueError("Expected a centered file model with the specified limit")
    return spec


class HuberRemix(nn.Module):
    """Use the release and each completed proposal at the same point in deck time."""
    def __init__(self,arm):
        super().__init__()
        specification(arm)
        self.arm = arm
        self.deck = base.WindowRemix("joint")
        self.register_buffer("taper",limit.taper(),persistent=False)

    @property
    def layers(self):
        return self.deck.layers

    def initial(self,batch):
        return self.deck.initial(batch)

    def render(self,dry,stems,state,*,export=False):
        candidate,after = self.deck.render(dry,stems,state,export=export)
        n = dry.size(-1)
        original = torch.cat((state[0][:,:3],stems[:,:3]),-1)[...,:n]
        reference = torch.cat((state[0][:,4],dry),-1)[...,:n]
        result = limit.protect(reference,original,candidate[:,:3],self.taper,
                               "local" if self.arm=="local" else "uniform")
        d,b,v = result.unbind(1)
        return torch.stack((d,b,v,reference-((d+b)+v)),dim=1),after

    def forward(self,dry,stems,*state):
        return self.render(dry,stems,state or self.initial(dry.size(0)))
