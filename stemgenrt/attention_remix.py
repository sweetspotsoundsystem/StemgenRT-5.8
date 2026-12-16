"""Read other frequency bands before correcting a prepared deck's stereo estimates."""
import torch
from torch import nn
from torch.nn import functional as F

from . import window_remix as base, window_spectrum as bank, band_attention as attention

SCHEMA = "attention-source-remix-v1"
ARMS = ("local","joint","fixed")
H,RATE,STEP,SIZE,DELAY = base.H,base.RATE,base.STEP,base.SIZE,base.DELAY
STATES,SHAPES = base.STATES,base.SHAPES


def specification(arm):
    if arm not in ARMS:
        raise ValueError("Unknown frequency attention comparison")
    spec = base.specification("joint")
    extra = sum(i*o for i,o in attention.DENSE)
    routing = 2*bank.BANDS**2*attention.CHANNELS
    added = (extra*bank.BANDS+routing)//4
    return spec|dict(schema=SCHEMA,arm=arm,parameters=spec["parameters"]+extra,
                attention_heads=attention.HEADS,head_width=attention.DEPTH,
                neighbor_radius=attention.RADIUS if arm=="local" else None,
                signal_dependent_routing=arm!="fixed",attention_floor=attention.FLOOR,
                added_dense_macs_per_hop=spec["added_dense_macs_per_hop"]+added)


def constants():
    return base.constants()|attention.constants()


def inspect_adapter(model,arm):
    spec = specification(arm)
    expected = tuple(zip(base.LAYERS,(base.WIDTH,)*5+(24,),strict=True))
    if (type(model) is not AttentionRemix or model.arm!=arm or len(model.layers)!=len(expected)
            or len(model.attention)!=len(attention.DENSE)
            or any(type(l) is not nn.Linear or (l.in_features,l.out_features)!=item or l.bias is None
                   for l,item in zip(model.layers,expected,strict=True))
            or any(type(l) is not nn.Linear or (l.in_features,l.out_features)!=item or l.bias is not None
                   for l,item in zip(model.attention,attention.DENSE,strict=True))
            or any(getattr(model,k).dtype!=v.dtype or not torch.equal(getattr(model,k).cpu(),v)
                   for k,v in constants().items())
            or sum(p.numel() for p in model.parameters())!=spec["parameters"]
            or any(p.dtype!=torch.float32 or not torch.isfinite(p).all() for p in model.parameters())):
        raise ValueError("Unexpected frequency attention model")
    return spec


class AttentionRemix(base.WindowRemix):
    """The readout changes. History, overlap, attenuation and dry alignment stay identical."""
    def __init__(self,arm):
        specification(arm)
        super().__init__("joint")
        self.arm = arm
        for k,v in attention.constants().items():
            self.register_buffer(k,v,persistent=False)
        self.attention = nn.ModuleList(nn.Linear(i,o,bias=False) for i,o in attention.DENSE)

    def weights(self,features,past):
        first,near,temporal,merge,wide,out = self.layers
        n = features.size(1)
        x = F.silu(first(features))
        x = x+F.silu(near(base.neighborhood(x,(-1,0,1))))
        history = torch.cat([past,x],1)
        center = history[:,6:6+n]
        context = torch.cat([history[:,i:i+n] for i in range(3,10)],-1)
        joint = F.silu(temporal(context))
        dense = F.silu(merge(torch.cat([center,joint],-1)))+center
        dense = dense+F.silu(wide(base.neighborhood(dense,(-9,-3,0,3,9))))
        result = attention.read(dense,self.attention,self.arm,self.positions,self.nearby)
        return base.LIMIT*torch.tanh(out(result)),history[:,n:].contiguous()
