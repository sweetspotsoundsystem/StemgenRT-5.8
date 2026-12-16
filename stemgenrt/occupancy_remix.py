"""Predict which physical reference should limit each foreground change.

A learned convex combination uses the unmodified proposal and two
radius-limited alternatives. The isolated branches can also remove
part of the error relative to their anchor when a single condition
gets a majority of the predicted mass. The combined output does not
have either individual branch's guarantee.
"""
import torch
from torch import nn
from torch.nn import functional as F

from . import overlap_remix as bank, selective_remix as bound
from . import specialist_exchange_stream as stream

SCHEMA = "occupancy-source-remix-v1"
ARMS = ("local","joint","latent")
SOURCES,H,RATE = bank.SOURCES,bank.H,bank.RATE
TAPS,L,CUES = bank.TAPS,bank.L,bank.CUES
INPUTS,HIDDEN,CONTEXT = bank.INPUTS,bank.HIDDEN,bank.CONTEXT
PRIVATE,MESSAGE = bank.PRIVATE,bank.MESSAGE
taper,limits,signals,route = bank.taper,bank.limits,bank.signals,bank.route
frames,flatten,link,original = bank.frames,bank.flatten,bank.link,bank.original
EDGE,EPS,PULL = bound.EDGE,bound.EPS,.50
LEVELS = ("absent","mixed","dominant")


def specification(arm):
    if arm not in ARMS:
        raise ValueError("Unknown occupancy comparison")
    ref = bank.specification("local" if arm=="local" else "joint")
    products = 3*2*3
    extra = 2*H*products+3*HIDDEN*len(LEVELS)
    return ref|dict(schema=SCHEMA,arm=arm,conditions=list(LEVELS),condition_labels=arm!="latent",
                    edge_samples=EDGE,energy_floor=EPS,maximum_pull=PULL,extra_inner_products=products,
                    added_dense_macs_per_hop=ref["added_dense_macs_per_hop"]+extra)


class OccupancyRemix(bank.OverlapRemix):
    """Estimate one categorical distribution per foreground in each emitted hop."""
    def __init__(self,arm):
        specification(arm)
        super().__init__("local" if arm=="local" else "joint")
        self.arm = arm
        self.register_buffer("edge",bound.edge_weights())
        self.heads = nn.ModuleList(nn.Linear(HIDDEN,len(LEVELS)) for _ in SOURCES)
        for head in self.heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def estimate(self,bands,dry,base):
        if not torch.jit.is_tracing():
            self.check(bands,dry,base)
        physical,gate = signals(dry,base,False)
        messages = []
        for x,layer,write in zip(bands,self.encode,self.write,strict=True):
            normal = x/torch.sqrt(x.square().mean(-1,keepdim=True)+1.e-6)
            messages.append(F.silu(write(F.silu(layer(normal)).flatten(-2))))
        rows,context = [],[]
        for i,left,right in self.routing:
            hidden = torch.cat((messages[i][...,:PRIVATE],messages[left][...,PRIVATE:PRIVATE+MESSAGE],
                                messages[right][...,PRIVATE+MESSAGE:],physical),dim=-1)
            state = F.silu(self.read[i](hidden))
            raw = self.filters[i](state)
            context.append(self.heads[i](state))
            rows.append(raw.reshape(raw.size(0),raw.size(1),2,INPUTS,L))
        filters = torch.tanh(torch.stack(rows,dim=3))*self.scale
        filters = filters*gate[:,:,None,:,None,None]
        return filters.flatten(-2),torch.stack(context,dim=2)

    def forward(self,bands,dry,base):
        return self.estimate(bands,dry,base)[0]


def inspect_adapter(model,arm):
    if (type(model) is not OccupancyRemix or model.arm!=arm or model.routing!=route(arm)
            or len(model.filters)!=3 or any(k.out_features!=2*INPUTS*L for k in model.filters)
            or len(model.heads)!=3 or any(k.weight.shape!=(3,HIDDEN) for k in model.heads)
            or not torch.equal(model.window.cpu(),taper()) or not torch.equal(model.scale.cpu(),limits())
            or not torch.equal(model.edge.cpu(),bound.edge_weights())
            or any(t.dtype!=torch.float32 or not torch.isfinite(t).all() for t in model.parameters())):
        raise ValueError("Changed occupancy filter or classifier")
    return dict(**specification(arm),parameters=sum(p.numel() for p in model.parameters()))


def anchored(x,y,probability,window):
    """Return a correction relative to one anchor, before the edge taper.

    Inputs x and y are the original and proposed signals minus the
    same anchor. Limit the weighted norm first. Then contract the
    constrained result toward the anchor if its adjusted confidence exceeds
    one half. The contraction is zero and has zero slope at the join.
    """
    def radius2(s):
        return (window*s.square()).sum((-1,-2),keepdim=True).clamp_min(EPS)
    before,after = radius2(x),radius2(y)
    scale = torch.sqrt(before/torch.maximum(before,after))
    factor = 1.-PULL*(2.*probability-1.).clamp_min(0.).square()
    return (factor*scale)*y-x


def interpolate(dry,old,proposed,probability,window):
    if not torch.jit.is_tracing():
        if (old.ndim!=4 or old.shape[1:3]!=(3,2) or min(old.shape)<=0 or old.size(-1)%H
                or proposed.shape!=old.shape or dry.shape!=old[:,0].shape
                or probability.shape!=(old.size(0),old.size(-1)//H,3,3)
                or window.shape!=(H,) or any(v.device!=old.device or v.dtype!=torch.float32
                    for v in (dry,old,proposed,probability,window))):
            raise ValueError("Expected one distribution for each stereo foreground hop")
    x,y,d = frames(old),frames(proposed),frames(dry[:,None])
    absent,mixed,dominant = probability[...,None,None].unbind(3)
    # Discount a confident pull to the farther endpoint. A perfectly
    # silent estimate cannot be pulled to dry by a mistaken solo label.
    level = (window*x.square()).sum((-1,-2),keepdim=True)
    rest = (window*(x-d).square()).sum((-1,-2),keepdim=True)
    total = (level+rest).clamp_min(EPS)
    first = anchored(x,y,absent*(2.*rest/total).clamp_max(1.),window)
    last = anchored(x-d,y-d,dominant*(2.*level/total).clamp_max(1.),window)
    delta = absent*first+mixed*(y-x)+dominant*last
    return flatten(x+window*delta)


def correct(adapter,dry,base,past,weights,logits):
    proposal = bank.apply_filters(dry,base,past,weights,adapter.window)
    primary = interpolate(dry,base[:,:3],proposal[:,:3],logits.softmax(-1),adapter.edge)
    return stream.combine(dry,primary.unbind(1))


def mix(adapter,bands,dry,base,past,previous):
    current,logits = adapter.estimate(bands,dry,base)
    weights = torch.cat((previous,current),dim=1)
    updated = correct(adapter,dry,base,past,weights,logits)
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
