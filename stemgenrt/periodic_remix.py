"""Short waveform forecasts as additional inputs to the adaptive stereo filters."""
import torch
from torch import nn
from torch.nn import functional as F

from . import adaptive_remix as parent, source_periods as periods
from . import specialist_exchange as link, specialist_exchange_stream as stream
from .activity_remix import signals

SCHEMA = "periodic-remix-v1"
ARMS = ("local","joint","smooth")
SOURCES, H, RATE = parent.SOURCES, parent.H, parent.RATE
TAPS, L, CUES = parent.TAPS,parent.L,parent.CUES
BAND, PRIVATE, MESSAGE = parent.BAND,parent.PRIVATE,parent.MESSAGE
HIDDEN, CONTEXT = parent.HIDDEN,parent.CONTEXT
KEEP = periods.KEEP
HISTORY = KEEP*periods.GROUP
FEATURES = CUES+16
EDGE = 8
MAX_CHANGE = .35
route, taper, limits = parent.route,parent.taper,parent.limits
original = parent.original
matrix_inputs, apply_filters = parent.matrix_inputs,parent.apply_filters


def edges():
    w = .5-.5*torch.cos(torch.arange(EDGE,dtype=torch.float32)*(torch.pi/EDGE))
    return torch.cat((w,torch.ones(H-2*EDGE,dtype=w.dtype),w.flip(0)))


def specification(arm):
    if arm not in ARMS:
        raise ValueError("Unknown periodic filter")
    ref = parent.specification("local" if arm=="local" else "joint")
    state = [*ref["state_floats"],4*2*KEEP]
    extra = 3*HIDDEN*(FEATURES-CUES+4)+2*H*4*3+periods.dense(arm=="smooth")
    return ref|dict(schema=SCHEMA,arm=arm,forecast_waveform=arm!="smooth",
                    forecast_features=FEATURES-CUES,readout_features=FEATURES,edge=EDGE,
                    forecast_coefficient=MAX_CHANGE,group=periods.GROUP,search_stride=periods.STEP,
                    lag_start=periods.FIRST,lag_end=periods.LAST,lags=periods.COUNT,
                    query_points=periods.POINTS,history_samples=HISTORY,
                    score_multiplier=periods.BETA,forecast_cap=periods.CAP,epsilon=periods.EPS,
                    state_floats=state,additional_state_floats=sum(state),
                    added_dense_macs_per_hop=ref["added_dense_macs_per_hop"]+extra)


class PeriodicRemix(parent.AdaptiveRemix):
    """Combine candidate continuations with nine-tap mid and side filters."""
    def __init__(self,arm):
        specification(arm)
        super().__init__("local" if arm=="local" else "joint")
        self.arm = arm
        self.read = nn.ModuleList(nn.Linear(CONTEXT+FEATURES,HIDDEN) for _ in SOURCES)
        self.mixers = nn.ModuleList(nn.Linear(HIDDEN,4) for _ in SOURCES)
        for layer in self.mixers:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.register_buffer("offsets",periods.offsets())
        self.register_buffer("basis",periods.reconstruction())
        self.register_buffer("edges",edges())

    def initial(self,batch):
        return (*super().initial(batch),self.window.new_zeros(batch,4,2,KEEP))

    def forward(self,bands,dry,base,history=None):
        if history is None:
            history = self.window.new_zeros(dry.size(0),4,2,KEEP)
        return self.advance(bands,dry,base,history)[0]

    def advance(self,bands,dry,base,history):
        if not torch.jit.is_tracing():
            self.check(bands,dry,base)
        forecast,score,after = periods.predict(base,history,self.offsets,self.basis)
        source = parent.frames(base)
        factor,extra = periods.restrict(forecast,score,source,parent.frames(dry[:,None]))
        signal = periods.current(source,self.basis) if self.arm=="smooth" else forecast
        physical,gate = signals(dry,base)
        physical = torch.cat((physical,extra),dim=-1)
        messages = []
        for x,layer,write in zip(bands,self.encode,self.write,strict=True):
            normal = x/torch.sqrt(x.square().mean(-1,keepdim=True)+1.e-6)
            messages.append(F.silu(write(F.silu(layer(normal)).flatten(-2))))
        rows,extra_weights = [],[]
        for i,left,right in self.routing:
            hidden = torch.cat((messages[i][...,:PRIVATE],messages[left][...,PRIVATE:PRIVATE+MESSAGE],
                                messages[right][...,PRIVATE+MESSAGE:],physical),dim=-1)
            values = F.silu(self.read[i](hidden))
            raw = self.filters[i](values)
            rows.append(raw.reshape(raw.size(0),raw.size(1),2,4,L))
            extra_weights.append(self.mixers[i](values))
        filters = torch.tanh(torch.stack(rows,dim=3))*self.scale
        filters = filters*gate[:,:,None,:,None,None]
        gains = torch.tanh(torch.stack(extra_weights,dim=2))*MAX_CHANGE
        change = torch.matmul(gains,(factor*signal).flatten(-2)).reshape(dry.size(0),-1,3,2,H)
        transfer = change*gate[...,None,None]*self.edges
        return filters.flatten(-2),transfer,after


def inspect_adapter(model,arm):
    if (type(model) is not PeriodicRemix or model.arm!=arm or model.routing!=route(arm)
            or len(model.read)!=3 or any(q.in_features!=CONTEXT+FEATURES for q in model.read)
            or len(model.mixers)!=3 or any(q.in_features!=HIDDEN or q.out_features!=4 for q in model.mixers)
            or not torch.equal(model.window.cpu(),taper()) or not torch.equal(model.scale.cpu(),limits())
            or not torch.equal(model.offsets.cpu(),periods.offsets()) or model.offsets.dtype!=torch.long
            or not torch.equal(model.basis.cpu(),periods.reconstruction()) or not torch.equal(model.edges.cpu(),edges())
            or any(t.dtype!=torch.float32 or not torch.isfinite(t).all() for t in model.parameters())):
        raise ValueError("Changed periodic adapter")
    return dict(**specification(arm),parameters=sum(p.numel() for p in model.parameters()))


def correct(adapter,dry,base,past,weights,transfer):
    filtered = apply_filters(dry,base,past,weights,adapter.window)
    return stream.combine(dry,(filtered[:,:3]+parent.flatten(transfer)).unbind(1))


def mix(adapter,bands,dry,base,past,previous,history):
    current,transfer,history = adapter.advance(bands,dry,base,history)
    weights = torch.cat((previous,current),dim=1)
    updated = correct(adapter,dry,base,past,weights,transfer)
    return updated,base[...,-H:].contiguous(),current[:,-1:].contiguous(),history


def render(peers,adapter,x,states,*,export=False):
    if not export:
        stream.check_state(peers,None,x,states[:13])
        b = x.size(0)
        if (len(states)!=16 or states[13].shape!=(b,4,2,H) or states[14].shape!=(b,1,2,3,4*L)
                or states[15].shape!=(b,4,2,KEEP) or any(q.device!=x.device or q.dtype!=x.dtype for q in states[13:])):
            raise ValueError("Missing original samples, previous coefficients or compressed history")
    bands,dry,base,after = original(peers,x,states,export=export)
    result,last,filters,history = mix(adapter,bands,dry,base,*states[13:])
    return result,(*after,last,filters,history)


class StreamingRemix(stream.StreamingAdapter):
    additional_states = ("prior_sources","prior_filters","prior_periods")

    def __init__(self,peers,adapter):
        super().__init__(peers,adapter,inspect_adapter)

    def initial_state(self,batch):
        return (*stream.begin(self.peers,batch),*self.adapter.initial(batch))

    def forward(self,x,*states):
        return render(self.peers,self.adapter,x,states or self.initial_state(x.size(0)))
