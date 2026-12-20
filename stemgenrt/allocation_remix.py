"""Predict filters for all four stems, then distribute their aggregate correction."""
import torch
from torch import nn
from torch.nn import functional as F

from . import adaptive_remix as parent
from . import specialist_exchange_stream as stream


SCHEMA = "allocation-remix-v1"
ARMS = ("local","joint","equal")
link, signals = parent.link,parent.signals
SOURCES, H, RATE = parent.SOURCES, parent.H, parent.RATE
BAND, PRIVATE, MESSAGE = parent.BAND,parent.PRIVATE,parent.MESSAGE
HIDDEN, CUES, CONTEXT = parent.HIDDEN,parent.CUES,parent.CONTEXT
TAPS, L = parent.TAPS,parent.L
route, taper, limits = parent.route,parent.taper,parent.limits
original, mix, render = parent.original,parent.mix,parent.render
matrix_inputs, apply_filters = parent.matrix_inputs,parent.apply_filters
LOGIT_LIMIT = 4.


def specification(arm):
    if arm not in ARMS:
        raise ValueError("Unknown allocation rule")
    spec = parent.specification("local" if arm=="local" else "joint")
    extra = CUES*HIDDEN+HIDDEN*8*L+4*HIDDEN*2
    return spec|dict(schema=SCHEMA,arm=arm,learned_split=arm!="equal",
            proposals=4,physical_only_other=True,logit_limit=LOGIT_LIMIT,
            allocation_modes=2,added_dense_macs_per_hop=spec["added_dense_macs_per_hop"]+extra)


def activity(dry,original):
    """Quiet inputs and outputs matching dry need little or no adjustment."""
    x,y = parent.frames(dry[:,None]),parent.frames(original)
    level = x.square().mean((-1,-2))
    norm = level.clamp_min(1.e-12)
    def confident(p):
        v = (p/norm-parent.FLOOR).clamp_min(0.)
        return (v/(parent.KNEE+v)).square()
    available = confident(y.square().mean((-1,-2)))
    shared = confident((y-x).square().mean((-1,-2)).amin(-1,keepdim=True))
    return available*shared*(level>1.e-12).to(level.dtype)


def allocate(bank,gate,shares,*,equal):
    """Constrain the four proposed filters together in each mode and frame.

    The result is a weighted projection onto the subspace of zero-sum
    changes. A zero activity entry receives neither a proposal nor a share of the mismatch.
    """
    gain = gate.unsqueeze(-2)
    raw = bank*gain.unsqueeze(-1)
    weights = gain if equal else gain*shares
    total = weights.sum(-1,keepdim=True)
    weights = weights/torch.where(total>0.,total,torch.ones_like(total))
    return raw-weights.unsqueeze(-1)*raw.sum(-2,keepdim=True)


class AllocationRemix(parent.AdaptiveRemix):
    """A fourth filter for residual Other sees only common waveform measurements."""
    def __init__(self,arm):
        specification(arm)
        super().__init__("local" if arm=="local" else "joint")
        self.arm = arm
        self.other_read = nn.Linear(CUES,HIDDEN)
        self.other_filter = nn.Linear(HIDDEN,8*L)
        self.shares = nn.ModuleList(nn.Linear(HIDDEN,2) for _ in range(4))
        for layer in (self.other_filter,*self.shares):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def proposals(self,bands,dry,base):
        if not torch.jit.is_tracing():
            self.check(bands,dry,base)
        physical,_ = signals(dry,base)
        messages = []
        for x,encode,write in zip(bands,self.encode,self.write,strict=True):
            normal = x/torch.sqrt(x.square().mean(-1,keepdim=True)+1.e-6)
            messages.append(F.silu(write(F.silu(encode(normal)).flatten(-2))))
        hidden,raw = [],[]
        for i,left,right in self.routing:
            row = torch.cat((messages[i][...,:PRIVATE],messages[left][...,PRIVATE:PRIVATE+MESSAGE],
                             messages[right][...,PRIVATE+MESSAGE:],physical),dim=-1)
            v = F.silu(self.read[i](row))
            hidden.append(v)
            raw.append(self.filters[i](v))
        residual = F.silu(self.other_read(physical))
        hidden.append(residual)
        raw.append(self.other_filter(residual))
        z = torch.stack([head(h) for h,head in zip(hidden,self.shares,strict=True)],dim=-1)
        scores = torch.softmax(LOGIT_LIMIT*torch.tanh(z/LOGIT_LIMIT),dim=-1)
        filters = torch.stack([v.reshape(v.size(0),v.size(1),2,4,L) for v in raw],dim=3)
        return (torch.tanh(filters)*self.scale).flatten(-2),scores

    def exchange(self,bands,dry,base):
        proposals,scores = self.proposals(bands,dry,base)
        weights = allocate(proposals,activity(dry,base),scores,equal=self.arm=="equal")
        # Physical subtraction implements the fourth row after interpolation.
        return weights[:,:,:,:3],scores

    def forward(self,bands,dry,base):
        return self.exchange(bands,dry,base)[0]


def inspect_adapter(model,arm):
    if (type(model) is not AllocationRemix or model.arm!=arm or model.routing!=route(arm)
            or not torch.equal(model.window.cpu(),taper()) or not torch.equal(model.scale.cpu(),limits())
            or len(model.shares)!=4 or model.other_filter.out_features!=8*L
            or model.other_read.in_features!=CUES
            or any(t.dtype!=torch.float32 or not torch.isfinite(t).all() for t in model.parameters())):
        raise ValueError("Changed allocation model")
    return dict(**specification(arm),parameters=sum(p.numel() for p in model.parameters()))


class StreamingRemix(stream.StreamingAdapter):
    additional_states = ("prior_sources","prior_filters")

    def __init__(self,peers,adapter):
        super().__init__(peers,adapter,inspect_adapter)

    def initial_state(self,batch):
        return (*stream.begin(self.peers,batch),*self.adapter.initial(batch))

    def forward(self,x,*states):
        return render(self.peers,self.adapter,x,states or self.initial_state(x.size(0)))
