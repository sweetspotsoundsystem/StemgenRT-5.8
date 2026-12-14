"""Decide how to correct three complex masks before the existing synthesis.

The local control has exactly the same projections as the joint model.
All information shared between sources refers to a single stereo frequency
bin in the current hop. The open arm removes the distance-to-identity gate.
"""
import torch
from torch import nn
from torch.nn import functional as F

from . import specialist_exchange_stream as stream
from .specialist_exchange import HOP, RATE, SOURCES
from ._model.bands import BAND_EDGES

SCHEMA = "stereo-mask-competition-v1"
ARMS = ("local","joint","open")
BINS, HIDDEN, SHARE = 513, 16, 4
OWN = HIDDEN-2*SHARE
LIMIT = .25


def bands():
    return torch.tensor([i for i,(a,b) in enumerate(zip(BAND_EDGES,BAND_EDGES[1:]))
                         for _ in range(b-a)],dtype=torch.long)


def specification(arm):
    if arm not in ARMS:
        raise ValueError("Unknown mask comparison")
    return dict(schema=SCHEMA,arm=arm,source_order=[*SOURCES,"other"],rate=RATE,hop=HOP,
                graph_alignment=HOP,flush_hops=1,algorithmic_latency_samples=256,lookahead_added_samples=0,
                additional_state_floats=0,frequency_bins=BINS,frequency_edges=list(BAND_EDGES),
                private=OWN,share=SHARE,hidden=HIDDEN,range_per_component=LIMIT,
                use_peer_masks=arm!="local",guard_identity=arm!="open",
                added_dense_macs_per_hop=3*BINS*HIDDEN*(8+HIDDEN+4),host_qualified=False)


def stereo(carrier,*,export=False):
    """Normalized channel levels and complex inter-channel coherence on the unmodified mixture."""
    a,b = (carrier[...,0],carrier[...,1]) if export else (carrier.real,carrier.imag)
    power = a.square()+b.square()
    rms = torch.sqrt(power.mean((1,3),keepdim=True).clamp_min(1.e-8))
    root = torch.sqrt(power+1.e-12)
    levels = torch.log1p(root/rms)
    den = root[:,0]*root[:,1]+1.e-6*rms[:,0].square()
    dot = (a[:,0]*a[:,1]+b[:,0]*b[:,1])/den
    cross = (b[:,0]*a[:,1]-a[:,0]*b[:,1])/den
    return torch.stack((levels[:,0],levels[:,1],dot,cross),-1)


def vectors(masks):
    """Convert from [batch,time,1,channel,bin,complex] to four values per bin."""
    return tuple(m[:, :, 0].transpose(-2,-3).flatten(-2) for m in masks)


def tensors(vectors):
    return tuple(v.reshape(*v.shape[:-1],2,2).transpose(-2,-3).unsqueeze(2) for v in vectors)


def radius(m):
    """Twice the complex distance to the nearer of zero and unity, saturated at one."""
    pairs = m.reshape(*m.shape[:-1],2,2)
    re,im = pairs[...,0],pairs[...,1]
    dist2 = torch.minimum(re.square(),(1.-re).square())+im.square()
    return (2.*dist2.clamp(max=.25).sqrt()).unsqueeze(-1)


def correct(m,raw,guard):
    """Fixed masks are detached. Zero and unity are exact fixed points of the guarded readout."""
    offset = LIMIT*torch.tanh(raw)
    if guard:
        offset = (offset.reshape(*m.shape[:-1],2,2)*radius(m)).flatten(-2)
    return m+offset


class Competition(nn.Module):
    def __init__(self,arm):
        super().__init__()
        specification(arm)
        self.arm = arm
        self.register_buffer("index",bands())
        self.inputs = nn.ModuleList(nn.Linear(8,HIDDEN) for _ in SOURCES)
        self.frequency = nn.ParameterList(nn.Parameter(torch.zeros(len(BAND_EDGES)-1,HIDDEN)) for _ in SOURCES)
        self.read = nn.ModuleList(nn.Linear(HIDDEN,HIDDEN) for _ in SOURCES)
        self.update = nn.ModuleList(nn.Linear(HIDDEN,4) for _ in SOURCES)
        for m in self.update:
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def check(self,masks,cues):
        if (len(masks)!=3 or cues.ndim!=4 or cues.shape[-2:]!=(BINS,4)
                or min(cues.shape)<1 or cues.device!=self.index.device
                or any(t.shape!=cues.shape or t.dtype!=torch.float32 or t.device!=cues.device
                       or t.requires_grad for t in (*masks,cues))):
            raise ValueError("Expected fixed stereo masks and carrier cues on the adapter device")

    def forward(self,masks,cues):
        if not torch.jit.is_tracing():
            self.check(masks,cues)
        hidden = []
        for inp,identity,m in zip(self.inputs,self.frequency,masks,strict=True):
            z = inp(torch.cat((m,cues),dim=-1))+identity.index_select(0,self.index)
            hidden.append(F.silu(z))
        adjusted = []
        for i,h in enumerate(hidden):
            if self.arm!="local":
                h = torch.cat((h[...,:OWN],hidden[(i-1)%3][...,OWN:OWN+SHARE],
                               hidden[(i+1)%3][...,OWN+SHARE:]),dim=-1)
            raw = self.update[i](F.silu(self.read[i](h)))
            adjusted.append(correct(masks[i],raw,self.arm!="open"))
        return tuple(adjusted)


def inspect_adapter(model,arm):
    if (type(model) is not Competition or model.arm!=arm or not torch.equal(model.index.cpu(),bands())
            or any(v.dtype!=torch.float32 or not torch.isfinite(v).all() for v in model.parameters())):
        raise ValueError("Invalid mask adapter or frequency assignment")
    return dict(**specification(arm),parameters=sum(v.numel() for v in model.parameters()))


def decode(peers,features):
    return tuple(peers[k].backbone.decode_masks(x) for k,x in zip(SOURCES,features,strict=True))


def render(peers,adapter,x,states,*,export=False):
    if not export:
        stream.check_state(peers,adapter,x,states)
    encoded,spectrum,wave,later = stream.analyze(peers,x,states,export=export)
    masks = decode(peers,encoded)
    if adapter is not None:
        masks = tensors(adapter(vectors(masks),stereo(spectrum,export=export)))
    outputs,tails = stream.synthesize(peers,masks,spectrum,wave,(states[3],states[8],states[12]),export=export)
    physical = (states[0][...,-HOP:] if export else
                torch.cat((states[0][...,-HOP:],x),-1)[...,:x.size(-1)])
    updated = (*later[:3],tails[0],*later[4:8],tails[1],*later[9:12],tails[2])
    return stream.combine(physical,outputs),updated


class StreamingCompetition(stream.StreamingAdapter):
    """Process a 128-sample hop with the same thirteen state tensors as the original model."""
    def __init__(self,peers,adapter):
        super().__init__(peers,adapter,inspect_adapter)

    def forward(self,x,*states):
        return render(self.peers,self.adapter,x,states or self.initial_state(x.size(0)))
