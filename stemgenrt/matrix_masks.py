"""Use either channel of the current mixture to correct a source in either ear.

The controller shares weights between ears. Reversing the input channels and
the channel labels on all supplied masks exchanges the rows and columns of
each complex two by two matrix. The frozen specialists need not be symmetric.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from . import mask_competition as mask, specialist_exchange_stream as stream
from .contextual_masks import gates, finish, FLOOR, FULL
from ._model.bands import BAND_EDGES

SCHEMA = "matrix-stereo-masks-v1"
ARMS = ("local","joint","diagonal")
SOURCES, H, RATE = mask.SOURCES, mask.HOP, mask.RATE
WIDTH, PRIVATE, SHARE = 10,4,3
LIMIT = mask.LIMIT/math.sqrt(2.)
MIN_EAR = 1.e-4


def specification(arm):
    if arm not in ARMS:
        raise ValueError("Unknown stereo matrix arm")
    parent = mask.specification("local" if arm=="local" else "joint")
    return parent|dict(schema=SCHEMA,arm=arm,hidden=WIDTH,private=PRIVATE,share=SHARE,
            range_per_component=LIMIT,extra_transforms=0,tied_ears=True,stereo_matrix=arm!="diagonal",
            frame_guard=True,peer_activity=True,active_floor=FLOOR,active_full=FULL,
            cross_channel_floor=MIN_EAR,added_dense_macs_per_hop=3*2*mask.BINS*WIDTH*(8+WIDTH+4))


def orient(v,c):
    """Put the coefficient and level of the receiving ear first in each row."""
    left,right = v[...,:2],v[...,2:]
    mirrored = torch.cat((right,left,c[...,1:2],c[...,:1],c[...,2:3],-c[...,3:4]),-1)
    return torch.stack((torch.cat((v,c),-1),mirrored),-2)


def support(x,*,export=False):
    """Avoid injecting the other channel into a physically silent ear."""
    power = (x[...,0].square()+x[...,1].square() if export else x.real.square()+x.imag.square())
    level = power.sum(-1).transpose(1,2)
    return (level/(level.sum(-1,keepdim=True)*MIN_EAR+1.e-12)).clamp(max=1.)[:,:,None,:,None]


def evidence(v,x,*,export=False):
    return mask.stereo(x,export=export),gates(v,x,export=export),support(x,export=export)


def apply_matrix(v,raw,activity,allow,diagonal=False):
    """Both arms use four predicted real numbers per output ear and bin.

    A fixed-bin anchor in both channels leaves the same mask unchanged.
    A confident ear can still borrow evidence when the opposite mask is
    uncertain. The control applies both corrections to its own carrier.
    """
    r = mask.radius(v)
    radius = r + .5*(1.-r)*r.flip(-2)
    offsets = (LIMIT*torch.tanh(raw))*radius*activity.unsqueeze(-1)
    same,opposite = offsets[...,:2],offsets[...,2:]*allow
    base = v+same.flatten(-2)
    if diagonal:
        return base+opposite.flatten(-2),torch.zeros_like(v)
    return base,opposite.flatten(-2)


class MatrixMasks(nn.Module):
    """One private encoder per specialist. Its two ear projections share parameters."""
    def __init__(self,arm):
        super().__init__()
        specification(arm)
        self.arm = arm
        self.register_buffer("index",mask.bands())
        self.inputs = nn.ModuleList(nn.Linear(8,WIDTH) for _ in SOURCES)
        self.frequency = nn.ParameterList(nn.Parameter(torch.zeros(len(BAND_EDGES)-1,WIDTH)) for _ in SOURCES)
        self.read = nn.ModuleList(nn.Linear(WIDTH,WIDTH) for _ in SOURCES)
        self.update = nn.ModuleList(nn.Linear(WIDTH,4) for _ in SOURCES)
        for m in self.update:
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self,masks,cues,activity,allow):
        if not torch.jit.is_tracing():
            mask.Competition.check(self,masks,cues)
            if (len(activity)!=3 or any(x.shape!=(*cues.shape[:2],1,1) for x in activity)
                    or allow.shape!=(*cues.shape[:2],1,2,1)
                    or any(x.requires_grad or x.dtype!=torch.float32 or x.device!=cues.device
                           for x in (*activity,allow))):
                raise ValueError("Expected three frozen frame gates and a stereo support check")
        hidden = []
        for inp,identity,v in zip(self.inputs,self.frequency,masks,strict=True):
            z = inp(orient(v,cues))+identity.index_select(0,self.index).unsqueeze(1)
            hidden.append(F.silu(z))
        results = []
        for i,h in enumerate(hidden):
            if self.arm!="local":
                h = torch.cat((h[...,:PRIVATE],hidden[(i-1)%3][...,PRIVATE:PRIVATE+SHARE],
                               hidden[(i+1)%3][...,PRIVATE+SHARE:]),-1)
            raw = self.update[i](F.silu(self.read[i](h)))
            results.append(apply_matrix(masks[i],raw,activity[i],allow,self.arm=="diagonal"))
        direct,cross = zip(*results,strict=True)
        return tuple(zip(mask.tensors(direct),mask.tensors(cross),strict=True))


def inspect_adapter(model,arm):
    expected = sum(n.numel() for n in model.parameters())
    if (type(model) is not MatrixMasks or model.arm!=arm or arm not in ARMS or expected!=1332
            or not torch.equal(model.index.cpu(),mask.bands())
            or any(t.dtype!=torch.float32 or not torch.isfinite(t).all() for t in model.parameters())):
        raise ValueError("Invalid matrix mask adapter")
    return dict(**specification(arm),parameters=expected)


def render(peers,adapter,x,states,*,export=False):
    if not export:
        stream.check_state(peers,adapter,x,states)
    features,spectrum,wave,after = stream.analyze(peers,x,states,export=export)
    stereo = mask.decode(peers,features)
    if adapter is not None:
        flat = mask.vectors(stereo)
        stereo = adapter(flat,*evidence(flat,spectrum,export=export))
    return finish(peers,x,states,after,stereo,spectrum,wave,export=export)


class StreamingMatrix(stream.StreamingAdapter):
    """One joint matrix update per hop using the original thirteen state tensors."""
    def __init__(self,peers,adapter):
        super().__init__(peers,adapter,inspect_adapter)

    def forward(self,x,*states):
        return render(self.peers,self.adapter,x,states or self.initial_state(x.size(0)))
