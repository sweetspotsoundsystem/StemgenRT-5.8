"""Single-hop masks for grouped fader training. No fader settings are needed on playback."""
import torch

from . import mask_competition as mask, specialist_exchange_stream as stream
from .coded_masks import CodedMasks, render
from .contextual_masks import gates, finish, FLOOR, FULL

ARMS = ("local","joint","trace")
SCHEMA = "fader-stereo-masks-v1"
SOURCES, H, RATE = mask.SOURCES,mask.HOP,mask.RATE


def specification(arm):
    if arm not in ARMS:
        raise ValueError("Unknown fader mask control")
    parent = mask.specification("local" if arm=="local" else "joint")
    return parent|dict(schema=SCHEMA,arm=arm,frame_guard=True,peer_activity=True,
                       active_floor=FLOOR,active_full=FULL,power_mean_tail=arm!="trace",inference_views=1)


class FaderMasks(CodedMasks):
    """The two joint arms have the same graph, initialization and training views."""
    def __init__(self,arm):
        specification(arm)
        super().__init__("local" if arm=="local" else "joint")
        self.arm = arm


def inspect_adapter(model,arm):
    expected = sum(n.numel() for n in model.parameters())
    if (type(model) is not FaderMasks or model.arm!=arm or arm not in ARMS or expected!=2412
            or not torch.equal(model.index.cpu(),mask.bands())
            or any(t.dtype!=torch.float32 or not torch.isfinite(t).all() for t in model.parameters())):
        raise ValueError("Invalid fader-trained mask adapter")
    return dict(**specification(arm),parameters=expected)


class StreamingFaders(stream.StreamingAdapter):
    """Use the same thirteen state tensors and one pass on raw stereo audio."""
    def __init__(self,peers,adapter):
        super().__init__(peers,adapter,inspect_adapter)

    def forward(self,x,*states):
        return render(self.peers,self.adapter,x,states or self.initial_state(x.size(0)))
