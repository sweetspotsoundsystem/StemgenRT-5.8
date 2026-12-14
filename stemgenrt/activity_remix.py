"""Causal changes in the activity of the four original estimates.

Each feature used for the adaptive filter is also compared at five scales
over the current and preceding 31 emitted hops. No separated sample, gain
or revised estimate is returned to an independent model.
"""
import torch
from torch import nn
from torch.nn import functional as F

from . import adaptive_remix as parent
from . import specialist_exchange as link, specialist_exchange_stream as stream

SCHEMA = "activity-source-remix-v1"
ARMS = ("local","joint","instant")
SOURCES, H, RATE = parent.SOURCES, parent.H, parent.RATE
TAPS, L, CUES = parent.TAPS,parent.L,parent.CUES
BAND, PRIVATE, MESSAGE = parent.BAND,parent.PRIVATE,parent.MESSAGE
HIDDEN, CONTEXT = parent.HIDDEN,parent.CONTEXT
SCALES = (2,4,8,16,32)
KEEP = SCALES[-1]-1
FEATURES = CUES*(1+len(SCALES))
route, taper, limits = parent.route,parent.taper,parent.limits
original = parent.original
matrix_inputs, apply_filters = parent.matrix_inputs,parent.apply_filters


def specification(arm):
    if arm not in ARMS:
        raise ValueError("Unknown activity filter")
    ref = parent.specification("local" if arm=="local" else "joint")
    state = [*ref["state_floats"],KEEP*CUES]
    extra = 3*HIDDEN*(FEATURES-CUES)
    return ref|dict(schema=SCHEMA,arm=arm,activity_hops=list(SCALES),uses_activity_history=arm!="instant",
                    readout_features=FEATURES,active_readout_features=CUES if arm=="instant" else FEATURES,
                    state_floats=state,additional_state_floats=sum(state),
                    added_dense_macs_per_hop=ref["added_dense_macs_per_hop"]+extra)


def signals(dry,base):
    """Give each hop the same contiguous layout regardless of the callback size."""
    b = dry.size(0)
    x = dry.reshape(b,2,-1,H).permute(0,2,1,3).reshape(-1,2,H).contiguous()
    y = base.reshape(b,4,2,-1,H).permute(0,3,1,2,4).reshape(-1,4,2,H).contiguous()
    values,gate = parent.signals(x,y)
    return values.reshape(b,-1,CUES),gate.reshape(b,-1,3)


def details(physical,history,instant=False):
    """Newest half minus preceding half, each averaged by a balanced sum.

    The older state is always returned in chronological order with the new
    rows appended, even for the control that zeros the difference features.
    """
    if not torch.jit.is_tracing():
        if (physical.ndim!=3 or physical.size(-1)!=CUES or min(physical.shape)<=0
                or history.shape!=(len(physical),KEEP,CUES) or history.device!=physical.device
                or history.dtype!=physical.dtype or physical.dtype!=torch.float32 or history.requires_grad):
            raise ValueError("Expected chronological physical features")
    prior = torch.cat((history,physical),dim=1)
    new = prior[:,-KEEP:].contiguous()
    features = [physical]
    if instant:
        features.extend([torch.zeros_like(physical)]*len(SCALES))
    else:
        for window in SCALES:
            left,right = prior[:,:-window//2],prior[:,window//2:]
            features.append((right-left)[:,KEEP+1-window:])
            prior = (right+left)*.5
    return torch.cat(features,dim=2),new


class ActivityRemix(nn.Module):
    """Coefficients for the unmodified nine-tap mid and side filter bank."""
    def __init__(self,arm):
        super().__init__()
        specification(arm)
        self.arm = arm
        self.routing = route(arm)
        self.encode = nn.ModuleList(nn.Linear(w,BAND) for w in link.WIDTHS)
        self.write = nn.ModuleList(nn.Linear(BAND*n,CONTEXT) for n in link.BANDS)
        self.read = nn.ModuleList(nn.Linear(CONTEXT+FEATURES,HIDDEN) for _ in SOURCES)
        self.filters = nn.ModuleList(nn.Linear(HIDDEN,8*L) for _ in SOURCES)
        for layer in self.filters:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.register_buffer("window",taper())
        self.register_buffer("scale",limits())

    def initial(self,batch):
        if type(batch) is not int or batch<=0:
            raise ValueError("Expected a positive number of streams")
        return (self.window.new_zeros(batch,4,2,H),self.window.new_zeros(batch,1,2,3,4*L),
                self.window.new_zeros(batch,KEEP,CUES))

    def check(self,bands,dry,base):
        if dry.ndim!=3 or dry.size(1)!=2 or min(dry.shape)<=0 or dry.size(-1)%H:
            raise ValueError("Expected complete stereo hops")
        b,t = dry.size(0),dry.size(-1)//H
        if (len(bands)!=3 or base.shape!=(b,4,2,t*H)
                or any(x.shape!=(b,t,n,w) for x,n,w in zip(bands,link.BANDS,link.WIDTHS,strict=True))
                or any(x.dtype!=torch.float32 or x.device!=self.window.device or x.requires_grad
                       for x in (*bands,dry,base))):
            raise ValueError("Expected fixed specialist features and outputs")

    def forward(self,bands,dry,base,history=None):
        if history is None:
            history = self.window.new_zeros(dry.size(0),KEEP,CUES)
        return self.advance(bands,dry,base,history)[0]

    def advance(self,bands,dry,base,history):
        if not torch.jit.is_tracing():
            self.check(bands,dry,base)
        physical,gate = signals(dry,base)
        physical,next_history = details(physical,history,self.arm=="instant")
        messages = []
        for x,layer,write in zip(bands,self.encode,self.write,strict=True):
            normal = x/torch.sqrt(x.square().mean(-1,keepdim=True)+1.e-6)
            messages.append(F.silu(write(F.silu(layer(normal)).flatten(-2))))
        rows = []
        for i,left,right in self.routing:
            hidden = torch.cat((messages[i][...,:PRIVATE],messages[left][...,PRIVATE:PRIVATE+MESSAGE],
                                messages[right][...,PRIVATE+MESSAGE:],physical),dim=-1)
            raw = self.filters[i](F.silu(self.read[i](hidden)))
            rows.append(raw.reshape(raw.size(0),raw.size(1),2,4,L))
        filters = torch.tanh(torch.stack(rows,dim=3))*self.scale
        filters = filters*gate[:,:,None,:,None,None]
        return filters.flatten(-2),next_history


def inspect_adapter(model,arm):
    if (type(model) is not ActivityRemix or model.arm!=arm or model.routing!=route(arm)
            or len(model.read)!=3 or any(q.in_features!=CONTEXT+FEATURES for q in model.read)
            or not torch.equal(model.window.cpu(),taper()) or not torch.equal(model.scale.cpu(),limits())
            or any(t.dtype!=torch.float32 or not torch.isfinite(t).all() for t in model.parameters())):
        raise ValueError("Changed filter bank")
    return dict(**specification(arm),parameters=sum(p.numel() for p in model.parameters()))


def mix(adapter,bands,dry,base,past,previous,history):
    current,history = adapter.advance(bands,dry,base,history)
    weights = torch.cat((previous,current),dim=1)
    updated = apply_filters(dry,base,past,weights,adapter.window)
    return updated,base[...,-H:].contiguous(),current[:,-1:].contiguous(),history


def render(peers,adapter,x,states,*,export=False):
    if not export:
        stream.check_state(peers,None,x,states[:13])
        b = x.size(0)
        if (len(states)!=16 or states[13].shape!=(b,4,2,H) or states[14].shape!=(b,1,2,3,4*L)
                or states[15].shape!=(b,KEEP,CUES) or any(q.device!=x.device or q.dtype!=x.dtype for q in states[13:])):
            raise ValueError("Missing original samples or previous filter coefficients")
    bands,dry,base,after = original(peers,x,states,export=export)
    result,last,filters,history = mix(adapter,bands,dry,base,*states[13:])
    return result,(*after,last,filters,history)


class StreamingRemix(stream.StreamingAdapter):
    additional_states = ("prior_sources","prior_filters","prior_activity")

    def __init__(self,peers,adapter):
        super().__init__(peers,adapter,inspect_adapter)

    def initial_state(self,batch):
        return (*stream.begin(self.peers,batch),*self.adapter.initial(batch))

    def forward(self,x,*states):
        return render(self.peers,self.adapter,x,states or self.initial_state(x.size(0)))
