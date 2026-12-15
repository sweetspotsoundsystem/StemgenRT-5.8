"""Predict frequency-dependent transfers between aligned stereo source estimates."""
import torch
from torch.nn import functional as F

from . import adaptive_remix as parent, stereo_moments as acoustic
from . import specialist_exchange as link, specialist_exchange_stream as stream

SCHEMA = "multiscale-remix-v1"
ARMS = ("local","joint","pooled")
SOURCES, H, RATE = parent.SOURCES, parent.H, parent.RATE
TAPS, L, CUES = parent.TAPS, parent.L, parent.CUES
BAND, PRIVATE, MESSAGE = parent.BAND, parent.PRIVATE, parent.MESSAGE
HIDDEN, CONTEXT = parent.HIDDEN, parent.CONTEXT
route, taper, limits = parent.route, parent.taper, parent.limits
original, signals = parent.original, parent.signals
matrix_inputs, apply_filters = parent.matrix_inputs, parent.apply_filters


def specification(arm):
    if arm not in ARMS:
        raise ValueError("Unknown multiscale filter arm")
    ref = parent.specification("local" if arm=="local" else "joint")
    increment = acoustic.dense(HIDDEN)
    return ref|dict(schema=SCHEMA,arm=arm,pooled=arm=="pooled",long_samples=2*H,
                   low_bins=acoustic.LOW,short_samples=acoustic.SHORT,windows=acoustic.WINDOWS,
                   stride=acoustic.STRIDE,slots=acoustic.SLOTS,features=acoustic.FEATURES,
                   projection_width=acoustic.WIDTH,edge=acoustic.EDGE,exchange_limit=acoustic.LIMIT,
                   normalization=acoustic.NORM,energy_floor=acoustic.FLOOR,moment_macs=increment,
                   added_dense_macs_per_hop=ref["added_dense_macs_per_hop"]+increment)


class MultiscaleRemix(parent.AdaptiveRemix):
    """Keep the same waveform history, filter taps, coefficient state and private routes."""
    def __init__(self,arm):
        specification(arm)
        super().__init__("local" if arm=="local" else "joint")
        self.arm = arm
        self.exchange = acoustic.Exchange(HIDDEN)

    def estimates(self,bands,dry,base):
        if not torch.jit.is_tracing():
            self.check(bands,dry,base)
        physical,gate = signals(dry,base)
        messages = []
        for x,layer,write in zip(bands,self.encode,self.write,strict=True):
            normal = x/torch.sqrt(x.square().mean(-1,keepdim=True)+1.e-6)
            messages.append(F.silu(write(F.silu(layer(normal)).flatten(-2))))
        rows,context = [],[]
        for i,left,right in self.routing:
            values = torch.cat((messages[i][...,:PRIVATE],messages[left][...,PRIVATE:PRIVATE+MESSAGE],
                                messages[right][...,PRIVATE+MESSAGE:],physical),dim=-1)
            hidden = F.silu(self.read[i](values))
            raw = self.filters[i](hidden)
            rows.append(raw.reshape(raw.size(0),raw.size(1),2,4,L))
            context.append(hidden)
        filters = torch.tanh(torch.stack(rows,dim=3))*self.scale
        filters = filters*gate[:,:,None,:,None,None]
        return filters.flatten(-2),tuple(context),gate

    def forward(self,bands,dry,base):
        return self.estimates(bands,dry,base)[0]


def inspect_adapter(model,arm):
    if (type(model) is not MultiscaleRemix or model.arm!=arm or model.routing!=route(arm)
            or type(model.exchange) is not acoustic.Exchange
            or len(model.read)!=3 or any(q.in_features!=CONTEXT+CUES for q in model.read)
            or not torch.equal(model.window.cpu(),taper()) or not torch.equal(model.scale.cpu(),limits())
            or any(t.dtype!=torch.float32 or not torch.isfinite(t).all() for t in model.parameters())):
        raise ValueError("Changed multiscale adapter")
    model.exchange.inspect(HIDDEN)
    return dict(**specification(arm),parameters=sum(p.numel() for p in model.parameters()))


def correct(adapter,dry,base,past,weights,context,gate):
    """Use the same past samples as the filter bank for the first long window."""
    y = apply_filters(dry,base,past,weights,adapter.window)
    frames = parent.frames(torch.cat((past,base),dim=-1))
    hidden = tuple(t.reshape(-1,HIDDEN) for t in context)
    move = adapter.exchange(frames[:,:-1].reshape(-1,4,2,H),frames[:,1:].reshape(-1,4,2,H),
            parent.frames(dry[:,None]).reshape(-1,2,H),hidden,gate.reshape(-1,3),adapter.arm=="pooled")
    delta = parent.flatten(move.reshape(dry.size(0),-1,3,2,H))
    return stream.combine(dry,(y[:,:3]+delta).unbind(1))


def mix(adapter,bands,dry,base,past,previous):
    current,context,gate = adapter.estimates(bands,dry,base)
    weights = torch.cat((previous,current),dim=1)
    updated = correct(adapter,dry,base,past,weights,context,gate)
    return updated,base[...,-H:].contiguous(),current[:,-1:].contiguous()


def render(peers,adapter,x,states,*,export=False):
    if not export:
        stream.check_state(peers,None,x,states[:13])
        b = x.size(0)
        if (len(states)!=15 or states[13].shape!=(b,4,2,H) or states[14].shape!=(b,1,2,3,4*L)
                or any(q.device!=x.device or q.dtype!=x.dtype for q in states[13:])):
            raise ValueError("Missing original samples or previous filter coefficients")
    bands,dry,base,after = original(peers,x,states,export=export)
    result,last,filters = mix(adapter,bands,dry,base,*states[13:])
    return result,(*after,last,filters)


class StreamingRemix(stream.StreamingAdapter):
    additional_states = ("prior_sources","prior_filters")

    def __init__(self,peers,adapter):
        super().__init__(peers,adapter,inspect_adapter)

    def initial_state(self,batch):
        return (*stream.begin(self.peers,batch),*self.adapter.initial(batch))

    def forward(self,x,*states):
        return render(self.peers,self.adapter,x,states or self.initial_state(x.size(0)))
