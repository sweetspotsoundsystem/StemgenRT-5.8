"""Use the timing of peaks in the rest of a mix to reshape a source within a hop.

No stem is fed back into the separator. Estimate the envelopes from the
uncorrected signals. Compare their true timing and a time reversal within
each emitted hop while giving each filter predictor the same measurements.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from . import adaptive_remix as remix, overlap_remix as filters
from . import specialist_exchange as link, specialist_exchange_stream as stream

SCHEMA = "modulation-source-remix-v1"
SOURCES, H, RATE = link.SOURCES, link.HOP, link.RATE
ARMS = ("local","joint","reflected")
TAPS,L = remix.TAPS,remix.L
BAND,PRIVATE,MESSAGE,HIDDEN = remix.BAND,remix.PRIVATE,remix.MESSAGE,remix.HIDDEN
CUES,CONTEXT,INPUTS = remix.CUES+12,remix.CONTEXT,8
taper,limits,frames,flatten = remix.taper,remix.limits,remix.frames,remix.flatten
route,original = remix.route,remix.original
matrix_inputs,apply_filters = filters.matrix_inputs,filters.apply_filters
WIDTH, EDGE, FLOOR = 9,16,1.e-12


def edge_window():
    angles = [math.pi*min(i,H-1-i,EDGE)/EDGE for i in range(H)]
    return torch.tensor([.5-.5*math.cos(a) for a in angles],dtype=torch.float32)


def specification(arm):
    if arm not in ARMS:
        raise ValueError("Unknown envelope timing")
    parent = remix.specification("local" if arm=="local" else "joint")
    extra = 3*HIDDEN*(CUES-remix.CUES+2*(INPUTS-4)*L)+2*2*3*(INPUTS-4)*L*H
    state = [INPUTS*2*H,3*2*INPUTS*L]
    names = parent["source_order"]
    return parent|dict(schema=SCHEMA,arm=arm,physical_cues=CUES,reflect_envelope=arm=="reflected",
           carriers=[*names,*(k+"_modulated" for k in names)],envelope_width=WIDTH,
           edge_samples=EDGE,envelope_floor=FLOOR,state_floats=state,additional_state_floats=sum(state),
           added_dense_macs_per_hop=parent["added_dense_macs_per_hop"]+extra)


def signals(dry,base):
    """Share the same physical features regardless of the timing control."""
    features,gate = remix.signals(dry,base)
    y = frames(base)
    rest = frames(dry[:,None])-y
    a,b = (x.square().mean(-2) for x in (y,rest))
    peak = b.amax(-1)/b.mean(-1).clamp_min(FLOOR)
    # Form the two roots separately to avoid underflow on a silent FP32 hop.
    def norm(x):
        return torch.sqrt(x.square().mean(-1).clamp_min(FLOOR**2))
    coincidence = (a*b).mean(-1)/(norm(a)*norm(b))
    movement = (b[...,1:]-b[...,:-1]).abs().mean(-1)/b.mean(-1).clamp_min(FLOOR)
    return torch.cat((features,torch.log1p(peak),coincidence,movement),dim=-1),gate


def contrast(rest):
    """Smooth stereo power using only samples inside the emitted hop."""
    power = rest.square().mean(-2)
    smooth = F.avg_pool1d(power.reshape(-1,4,H),WIDTH,stride=1,padding=WIDTH//2,
                          count_include_pad=False).reshape_as(power)
    center = smooth.mean(-1,keepdim=True)
    return (smooth-center)/(smooth+center).clamp_min(FLOOR)


def modulate(dry,base,edge,reflected=False):
    """Make a bounded signal with zero stereo inner product against its source.

    With energy e and taper w, subtract the mean of the contrast weighted
    by e*w. Applying w after centering preserves the zero inner product.
    Both channels use one scalar at each sample. No mix phase is assumed.
    """
    y = frames(base)
    level = contrast(frames(dry[:,None])-y)
    if reflected:
        level = level.flip(-1)
    measure = y.square().mean(-2)*edge
    mass = measure.sum(-1,keepdim=True)
    center = (measure*level).sum(-1,keepdim=True)/mass.clamp_min(FLOOR)
    scale = .5*edge*(level-center).clamp(-2.,2.)
    scale = scale*(mass>=FLOOR).to(scale.dtype)
    return torch.cat((base,flatten(y*scale.unsqueeze(-2))),dim=1)


class ModulationRemix(nn.Module):
    """Predict a stereo filter bank from current specialist features and original audio."""
    def __init__(self,arm):
        super().__init__()
        specification(arm)
        self.arm = arm
        self.routing = route(arm)
        self.encode = nn.ModuleList(nn.Linear(w,BAND) for w in link.WIDTHS)
        self.write = nn.ModuleList(nn.Linear(BAND*n,CONTEXT) for n in link.BANDS)
        self.read = nn.ModuleList(nn.Linear(CONTEXT+CUES,HIDDEN) for _ in SOURCES)
        self.filters = nn.ModuleList(nn.Linear(HIDDEN,2*INPUTS*L) for _ in SOURCES)
        for layer in self.filters:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.register_buffer("window",taper())
        self.register_buffer("edge",edge_window())
        self.register_buffer("scale",limits())

    def initial(self,batch):
        if type(batch) is not int or batch<=0:
            raise ValueError("Expected a positive number of streams")
        return self.window.new_zeros(batch,INPUTS,2,H),self.window.new_zeros(batch,1,2,3,INPUTS*L)

    def check(self,bands,dry,base):
        if dry.ndim!=3 or dry.size(1)!=2 or min(dry.shape)<=0 or dry.size(-1)%H:
            raise ValueError("Expected complete stereo hops")
        b,t = dry.size(0),dry.size(-1)//H
        if (len(bands)!=3 or base.shape!=(b,4,2,t*H)
                or any(x.shape!=(b,t,n,w) for x,n,w in zip(bands,link.BANDS,link.WIDTHS,strict=True))
                or any(x.dtype!=torch.float32 or x.device!=self.window.device or x.requires_grad
                       for x in (*bands,dry,base))):
            raise ValueError("Expected fixed specialist features and outputs")

    def carriers(self,dry,base):
        return modulate(dry,base,self.edge,self.arm=="reflected")

    def forward(self,bands,dry,base):
        if not torch.jit.is_tracing():
            self.check(bands,dry,base)
        physical,gate = signals(dry,base)
        messages = []
        for x,layer,write in zip(bands,self.encode,self.write,strict=True):
            normal = x/torch.sqrt(x.square().mean(-1,keepdim=True)+1.e-6)
            messages.append(F.silu(write(F.silu(layer(normal)).flatten(-2))))
        rows = []
        for i,left,right in self.routing:
            hidden = torch.cat((messages[i][...,:PRIVATE],messages[left][...,PRIVATE:PRIVATE+MESSAGE],
                                messages[right][...,PRIVATE+MESSAGE:],physical),dim=-1)
            raw = self.filters[i](F.silu(self.read[i](hidden)))
            rows.append(raw.reshape(raw.size(0),raw.size(1),2,INPUTS,L))
        filters = torch.tanh(torch.stack(rows,dim=3))*self.scale
        filters = filters*gate[:,:,None,:,None,None]
        return filters.flatten(-2)


def inspect_adapter(model,arm):
    if (type(model) is not ModulationRemix or model.arm!=arm or model.routing!=route(arm)
            or not torch.equal(model.edge.cpu(),edge_window())
            or not torch.equal(model.window.cpu(),taper()) or not torch.equal(model.scale.cpu(),limits())
            or any(t.dtype!=torch.float32 or not torch.isfinite(t).all() for t in model.parameters())):
        raise ValueError("Changed filter bank")
    return dict(**specification(arm),parameters=sum(p.numel() for p in model.parameters()))


def mix(adapter,bands,dry,base,past,previous):
    current = adapter(bands,dry,base)
    weights = torch.cat((previous,current),dim=1)
    bank = adapter.carriers(dry,base)
    updated = apply_filters(dry,bank,past,weights,adapter.window)
    return updated,bank[...,-H:].contiguous(),current[:,-1:].contiguous()


def render(peers,adapter,x,states,*,export=False):
    if not export:
        stream.check_state(peers,None,x,states[:13])
        b = x.size(0)
        if (len(states)!=15 or states[13].shape!=(b,INPUTS,2,H) or states[14].shape!=(b,1,2,3,INPUTS*L)
                or any(q.device!=x.device or q.dtype!=x.dtype for q in states[13:])):
            raise ValueError("Missing original samples or previous filter coefficients")
    bands,dry,base,after = original(peers,x,states,export=export)
    result,last,filters = mix(adapter,bands,dry,base,*states[13:])
    return result,(*after,last,filters)


class StreamingRemix(stream.StreamingAdapter):
    additional_states = ("prior_carriers","prior_filters")

    def __init__(self,peers,adapter):
        super().__init__(peers,adapter,inspect_adapter)

    def initial_state(self,batch):
        return (*stream.begin(self.peers,batch),*self.adapter.initial(batch))

    def forward(self,x,*states):
        return render(self.peers,self.adapter,x,states or self.initial_state(x.size(0)))
