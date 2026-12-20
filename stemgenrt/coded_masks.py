"""One stereo mask update per hop. Training can use several polarities of the same stems.

The unweighted control and the response-weighted joint model share every inference
operation. A local control retains the same activity checks as both joint models.
"""
import torch

from . import mask_competition as mask, specialist_exchange_stream as stream
from .contextual_masks import gates, finish, FLOOR, FULL

ARMS = ("local","joint","uniform")
SCHEMA = "coded-stereo-masks-v1"
SOURCES, H, RATE = mask.SOURCES, mask.HOP, mask.RATE


def specification(arm):
    if arm not in ARMS:
        raise ValueError("Unknown polarity training arm")
    parent = mask.specification("local" if arm=="local" else "joint")
    return parent|dict(schema=SCHEMA,arm=arm,frame_guard=True,peer_activity=True,
                       active_floor=FLOOR,active_full=FULL,training_response_weighting=arm!="uniform",
                       inference_views=1)


class CodedMasks(mask.Competition):
    """Apply the same tapered complex updates, conditioned on frame activity."""
    def __init__(self,arm):
        specification(arm)
        super().__init__("local" if arm=="local" else "joint")
        self.arm = arm

    def forward(self,masks,cues,activity):
        if not torch.jit.is_tracing():
            if (len(activity)!=3 or any(v.dtype!=torch.float32 or v.device!=cues.device or v.requires_grad
                    or v.shape!=(*cues.shape[:2],1,1) for v in activity)):
                raise ValueError("Expected three frozen activity gates")
        adjusted = super().forward(masks,cues)
        return tuple(m+(y-m)*g for m,y,g in zip(masks,adjusted,activity,strict=True))


def inspect_adapter(model,arm):
    expected = sum(n.numel() for n in model.parameters())
    if (type(model) is not CodedMasks or model.arm!=arm or arm not in ARMS or expected!=2412
            or not torch.equal(model.index.cpu(),mask.bands())
            or any(t.dtype!=torch.float32 or not torch.isfinite(t).all() for t in model.parameters())):
        raise ValueError("Invalid polarity-trained mask adapter")
    return dict(**specification(arm),parameters=expected)


def render(peers,adapter,x,states,*,export=False):
    if not export:
        stream.check_state(peers,adapter,x,states)
    features,spectrum,wave,after = stream.analyze(peers,x,states,export=export)
    stereo = mask.decode(peers,features)
    if adapter is not None:
        cues = mask.stereo(spectrum,export=export)
        flat = mask.vectors(stereo)
        stereo = mask.tensors(adapter(flat,cues,gates(flat,spectrum,export=export)))
    return finish(peers,x,states,after,stereo,spectrum,wave,export=export)


class StreamingCoded(stream.StreamingAdapter):
    """Use the original thirteen state tensors. No polarity changes during playback."""
    def __init__(self,peers,adapter):
        super().__init__(peers,adapter,inspect_adapter)

    def forward(self,x,*states):
        return render(self.peers,self.adapter,x,states or self.initial_state(x.size(0)))
