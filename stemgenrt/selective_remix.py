"""Apply a single physical bound to each foreground correction.

Keep Drums and Bass near zero in the mute test and Vocals near the dry
waveform in the solo test. No guarantee is made for the other controls.
Each output uses its own allowance. There is no prediction feedback.
"""
import math

import torch

from . import overlap_remix as bank, specialist_exchange_stream as stream

SCHEMA = "selective-source-remix-v1"
ARMS = ("local","joint","tapered")
SOURCES, H, RATE = bank.SOURCES,bank.H,bank.RATE
TAPS, L, CUES = bank.TAPS, bank.L, bank.CUES
INPUTS, HIDDEN, CONTEXT = bank.INPUTS, bank.HIDDEN, bank.CONTEXT
taper, limits, signals, route = bank.taper,bank.limits,bank.signals,bank.route
frames, flatten, link = bank.frames,bank.flatten,bank.link
original = bank.original
EDGE, ROUND_DB, EPS = 8,.02,1.e-18
MAX_RATIO = 10.**(ROUND_DB/10.)


def specification(arm):
    if arm not in ARMS:
        raise ValueError("Unknown selective bound comparison")
    ref = bank.specification("local" if arm=="local" else "joint")
    active = arm!="tapered"
    products = 3*4 if active else 0
    return ref|dict(schema=SCHEMA,arm=arm,edge_samples=EDGE,guard=active,
                    centres=["zero","zero","dry"] if active else [],
                    energy_floor=EPS,rounding_db=ROUND_DB,extra_inner_products=products,
                    added_dense_macs_per_hop=ref["added_dense_macs_per_hop"]+2*H*products)


def edge_weights():
    edge = torch.arange(EDGE,dtype=torch.float64)
    rise = .5-.5*torch.cos(edge*math.pi/EDGE)
    return torch.cat((rise,torch.ones(H-2*EDGE,dtype=torch.float64),rise.flip(0))).float()


class SelectiveRemix(bank.OverlapRemix):
    """Use the same eight waveforms and overlap features as the unrestricted filter."""
    def __init__(self,arm):
        specification(arm)
        super().__init__("local" if arm=="local" else "joint")
        self.arm = arm
        self.register_buffer("edges",edge_weights())


def inspect_adapter(model,arm):
    if (type(model) is not SelectiveRemix or model.arm!=arm or model.routing!=route(arm)
            or len(model.filters)!=3 or any(k.out_features!=2*INPUTS*L for k in model.filters)
            or not torch.equal(model.window.cpu(),taper()) or not torch.equal(model.scale.cpu(),limits())
            or not torch.equal(model.edges.cpu(),edge_weights())
            or any(t.dtype!=torch.float32 or not torch.isfinite(t).all() for t in model.parameters())):
        raise ValueError("Changed selective filter bank")
    return dict(**specification(arm),parameters=sum(p.numel() for p in model.parameters()))


def centres(dry):
    return torch.stack((torch.zeros_like(dry),torch.zeros_like(dry),dry),dim=1)


def project(dry,old,proposed,window,active):
    """Constrain each weighted radius before applying the taper.

    The convexity of squared error bounds the unweighted final norm. A
    last check compares actual float32 values including the subtraction
    from the dry signal. A failed check leaves that output hop unchanged.
    """
    if not torch.jit.is_tracing():
        if (old.ndim!=4 or old.shape[1:3]!=(3,2) or min(old.shape)<=0 or old.size(-1)%H
                or proposed.shape!=old.shape or dry.shape!=old[:,0].shape
                or window.shape!=(H,) or type(active) is not bool
                or any(x.dtype!=torch.float32 or x.device!=old.device for x in (dry,old,proposed,window))):
            raise ValueError("Aligned stereo hop sequences and a float32 taper required")
    a = frames(old)
    delta = frames(proposed)-a
    if not active:
        return flatten(a+window*delta)
    c = frames(centres(dry))
    x = a-c
    y = frames(proposed)-c

    def energy(signal):
        return signal.square().sum((-1,-2),keepdim=True)

    def radius2(signal):
        return (window*signal.square()).sum((-1,-2),keepdim=True).clamp_min(EPS)

    budget = radius2(x)
    request = radius2(y)
    scale = torch.sqrt(budget/torch.maximum(request,budget))
    # Write only the change. This is exactly the identity at neutral weights.
    adjust = delta+torch.where(request>budget,(scale-1.)*y,torch.zeros_like(y))
    changed = a+window*adjust
    allowed = energy(changed-c)<=MAX_RATIO*energy(x)
    return flatten(torch.where(allowed,changed,a))


def correct(adapter,dry,base,past,weights):
    proposal = bank.apply_filters(dry,base,past,weights,adapter.window)
    primary = project(dry,base[:,:3],proposal[:,:3],adapter.edges,adapter.arm!="tapered")
    return stream.combine(dry,primary.unbind(1))


def mix(adapter,bands,dry,base,past,previous):
    current = adapter(bands,dry,base)
    weights = torch.cat((previous,current),dim=1)
    updated = correct(adapter,dry,base,past,weights)
    return updated,base[...,-H:].contiguous(),current[:,-1:].contiguous()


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
