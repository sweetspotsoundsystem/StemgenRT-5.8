"""Learn a residual on each specialist's band features immediately before mask decoding.

Each specialist produces a private vector and two smaller messages from
the last local/global layer. The control keeps both messages. The other
arms route them around opposite directions of a three-node ring. Every
projection and parameter has the same shape and number of uses in all arms.
"""
import torch
from torch import nn
from torch.nn import functional as F

from ._model.bands import BAND_EDGES
from .specialist import BASS_BAND_EDGES

SOURCES = ("drums", "bass", "vocals")
EDGES = (BAND_EDGES, BASS_BAND_EDGES, BAND_EDGES)
BANDS = tuple(len(x)-1 for x in EDGES)
WIDTHS = (96, 80, 96)
ARMS = ("local", "current", "previous")
PRIVATE, MESSAGE, HIDDEN = 32, 8, 32
TOTAL = PRIVATE + 2*MESSAGE
HOP, RATE = 128, 44100
SCHEMA = "specialist-band-exchange-v1"


def overlap(source, target):
    """Map flat band averages by intersection length in the common 513-bin spectrum."""
    for grid in (source, target):
        if (len(grid)<2 or grid[0]!=0 or grid[-1]!=513 or any(type(k) is not int for k in grid)
                or any(a>=b for a,b in zip(grid,grid[1:]))):
            raise ValueError("Expected strictly increasing physical frequency partitions")
    return torch.tensor([[max(0, min(b,d)-max(a,c))/(b-a) for c,d in zip(source,source[1:])]
                         for a,b in zip(target,target[1:])], dtype=torch.float32)


def schedule(arm):
    if arm not in ARMS:
        raise ValueError("Unknown communication setting")
    return tuple((i, i if arm=="local" else (i-1)%3, i if arm=="local" else (i+1)%3)
                 for i in range(3))


def specification(arm):
    route = schedule(arm)
    maps = sum(BANDS[i]*BANDS[j]*MESSAGE for i,row in enumerate(route)
               for j in row[1:] if EDGES[i] != EDGES[j])
    cost = sum(n*(w*TOTAL + TOTAL*HIDDEN + HIDDEN*w) for n,w in zip(BANDS,WIDTHS))
    return dict(schema=SCHEMA, arm=arm, hop=HOP, rate=RATE, graph_alignment=128, flush_hops=1,
                source_order=[*SOURCES,"other"], input_widths=list(WIDTHS), bands=list(BANDS),
                edges=[list(x) for x in EDGES], routes=[list(x) for x in route],
                private=PRIVATE, message=MESSAGE, hidden=HIDDEN, added_dense_macs_per_hop=cost+maps,
                additional_state_floats=sum(BANDS)*2*MESSAGE if arm=="previous" else 0,
                algorithmic_latency_samples=256, lookahead_added_samples=0, host_qualified=False)


class Exchange(nn.Module):
    """Residual is zero at initialization. No current-hop feedback into any recurrent state."""
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.route = schedule(arm)
        self.write = nn.ModuleList(nn.Linear(w,TOTAL) for w in WIDTHS)
        self.read = nn.ModuleList(nn.Linear(TOTAL,HIDDEN) for _ in WIDTHS)
        self.identity = nn.ParameterList(nn.Parameter(torch.zeros(n,HIDDEN)) for n in BANDS)
        self.update = nn.ModuleList(nn.Linear(HIDDEN,w) for w in WIDTHS)
        for layer in self.update:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.register_buffer("to_bass",overlap(BAND_EDGES,BASS_BAND_EDGES))
        self.register_buffer("from_bass",overlap(BASS_BAND_EDGES,BAND_EDGES))

    def initial(self, batch, device=None):
        if type(batch) is not int or batch<1:
            raise ValueError("Invalid stream count")
        if self.arm!="previous":
            return None
        return torch.zeros(batch,1,sum(BANDS),2*MESSAGE,device=device or self.to_bass.device)

    def _check(self, features, history):
        if len(features)!=3 or features[0].ndim!=4:
            raise ValueError("Expected the three final band tensors")
        b,t = features[0].shape[:2]
        if b<1 or t<1 or any(x.shape!=(b,t,n,w) or x.dtype!=torch.float32 or x.device!=self.to_bass.device
                 for x,n,w in zip(features,BANDS,WIDTHS,strict=True)):
            raise ValueError("Wrong specialist order, shape or device")
        if self.arm=="previous":
            if (history is None or history.shape!=(b,1,sum(BANDS),2*MESSAGE)
                    or history.dtype!=torch.float32 or history.device!=features[0].device):
                raise ValueError("Supply the last two outgoing messages per band")
        elif history is not None:
            raise ValueError("This route has no extra state")

    def align(self, x, source, target):
        if EDGES[source]==EDGES[target]:
            return x
        matrix = self.to_bass if target==1 else self.from_bass
        return torch.matmul(matrix,x)

    def route_messages(self, outgoing, history):
        # Save the raw outgoing messages before shifting, even for one-hop calls.
        next_history = None
        if self.arm=="previous":
            combined = torch.cat(outgoing,dim=2)
            next_history = combined[:,-1:].clone()
            delayed = torch.cat((history,combined[:,:-1]),dim=1)
            outgoing = delayed.split(BANDS,dim=2)
        pairs = []
        for i,left,right in self.route:
            a = self.align(outgoing[left][...,:MESSAGE],left,i)
            b = self.align(outgoing[right][...,MESSAGE:],right,i)
            pairs.append(torch.cat((a,b),dim=-1))
        return tuple(pairs),next_history

    def forward(self, features, history=None):
        if not torch.jit.is_tracing():
            self._check(features,history)
        private, public, scales = [], [], []
        for x, projection in zip(features,self.write,strict=True):
            scale = torch.sqrt(x.square().mean(-1,keepdim=True)+1.e-6)
            values = projection(x/scale)
            private.append(values[...,:PRIVATE])
            public.append(values[...,PRIVATE:])
            scales.append(scale)
        peers,next_history = self.route_messages(public,history)
        result = []
        for i,x in enumerate(features):
            mixed = torch.cat((private[i],peers[i]),dim=-1)
            z = F.silu(self.read[i](mixed) + self.identity[i])
            result.append(x + (.25*scales[i])*self.update[i](z))
        return tuple(result),next_history


def inspect_adapter(model,arm):
    """Refuse corrupted output matrices or changes to the fixed frequency maps."""
    if type(model) is not Exchange or model.arm!=arm or model.route!=schedule(arm):
        raise ValueError("Unexpected communication module")
    for value,src,dst in ((model.to_bass,BAND_EDGES,BASS_BAND_EDGES),
                          (model.from_bass,BASS_BAND_EDGES,BAND_EDGES)):
        if not torch.equal(value.cpu(),overlap(src,dst)):
            raise ValueError("The frequency mapping changed")
    if any(x.dtype!=torch.float32 or not torch.isfinite(x).all() for x in model.parameters()):
        raise ValueError("Invalid adapter")
    return dict(**specification(arm),parameters=sum(p.numel() for p in model.parameters()))
