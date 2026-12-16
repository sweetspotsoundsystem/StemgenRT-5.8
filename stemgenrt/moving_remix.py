"""Use identical centered file models to compare fader objectives."""
from torch import nn

from . import guarded_remix as base

SCHEMA = "moving-source-remix-v1"
ARMS = ("local","joint","static")
H,RATE,STEP,SIZE,DELAY = base.H,base.RATE,base.STEP,base.SIZE,base.DELAY
STATES,SHAPES = base.STATES,base.SHAPES
constants = base.constants


def specification(arm):
    if arm not in ARMS:
        raise ValueError("Unknown training comparison")
    return base.specification("joint")|dict(schema=SCHEMA,arm=arm)


def inspect_adapter(model,arm):
    spec = specification(arm)
    if (type(model) is not MovingRemix or model.arm!=arm
            or sum(p.numel() for p in model.parameters())!=spec["parameters"]
            or base.inspect_adapter(model.deck,"joint")!=base.specification("joint")):
        raise ValueError("Expected identical centered file models")
    return spec


class MovingRemix(nn.Module):
    """The comparison label never changes the computation in the playback graph."""
    def __init__(self,arm):
        super().__init__()
        specification(arm)
        self.arm = arm
        self.deck = base.GuardedRemix("joint")

    @property
    def layers(self):
        return self.deck.layers

    def initial(self,batch):
        return self.deck.initial(batch)

    def render(self,dry,stems,state,*,export=False):
        return self.deck.render(dry,stems,state,export=export)

    def forward(self,dry,stems,*state):
        return self.deck(dry,stems,*state)
