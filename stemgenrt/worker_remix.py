"""Redistribute audio with the three workers' current and previous GRU summaries."""
import torch
from torch import nn
from torch.nn import functional as F

from . import hop_remix as short
from . import specialist_exchange_stream as stream

SCHEMA = "worker-source-remix-v1"
ARMS = ("local","joint","blind")
SOURCES,H,RATE = short.SOURCES,short.H,short.RATE
SIZE,BANDS,HISTORY,WIDTH = short.SIZE,short.BANDS,short.HISTORY,short.WIDTH
bank,source,balls,ceiling = short.bank,short.source,short.balls,short.ceiling
SHAPES,LAYERS,LIMIT = short.SHAPES,short.LAYERS,short.LIMIT
frames,flatten,constants,protect = short.frames,short.flatten,short.constants,short.protect

GLOBAL = (2,7,11)
WIDTHS = (192,160,192)
VALUES = sum(WIDTHS)
PROJECTION = ((2*VALUES,32),(32,4*WIDTH))


def specification(arm):
    if arm not in ARMS:
        raise ValueError("Unknown worker comparison")
    spec = short.specification("local" if arm=="local" else "joint")
    # Count both projections and all feature-wise multiply-adds even for Blind.
    macs = sum(i*o for i,o in PROJECTION)+2*BANDS*WIDTH
    size = sum((i+1)*o for i,o in PROJECTION)
    return spec|dict(schema=SCHEMA,arm=arm,parameters=spec["parameters"]+size,
                     added_dense_macs_per_hop=spec["added_dense_macs_per_hop"]+macs,
                     worker_states=list(GLOBAL),worker_widths=list(WIDTHS),
                     worker_differences=True,worker_conditioning=arm!="blind",
                     modulation_layers=[list(t) for t in PROJECTION],
                     inline_function="emit_inline",extra_queue_samples=0,
                     inline_alignment_samples=H-1,inline_delay_samples=2*H-1)


def inspect_adapter(model,arm):
    info = specification(arm)
    if (type(model) is not WorkerRemix or model.arm!=arm
            or len(model.layers)!=len(LAYERS) or len(model.projection)!=len(PROJECTION)
            or any(type(m) is not nn.Linear or (m.in_features,m.out_features)!=shape
                   for m,shape in zip((*model.layers,*model.projection),LAYERS+PROJECTION,strict=True))
            or any(t.dtype!=torch.float32 or not torch.isfinite(t).all() for t in model.parameters())
            or sum(p.numel() for p in model.parameters())!=info["parameters"]
            or any(getattr(model,k).dtype!=v.dtype or not torch.equal(getattr(model,k).cpu(),v)
                   for k,v in constants().items())):
        raise ValueError("Changed worker transfer")
    return info


def last_layer(states):
    """One summary per stream, at the last completed worker call."""
    return torch.cat([states[j][-1] for j in GLOBAL],dim=-1)


class WorkerRemix(short.HopRemix):
    """Apply a common set of gains and shifts to the frequency bands of this hop."""
    def __init__(self,arm):
        specification(arm)
        super().__init__("local" if arm=="local" else "joint")
        self.arm = arm
        self.projection = nn.ModuleList(nn.Linear(i,o) for i,o in PROJECTION)

    def condition(self,memory):
        previous,current = memory[:,:-1],memory[:,1:]
        cues = torch.cat((current,current-previous),dim=-1)
        reduce,expand = self.projection
        values = torch.tanh(expand(F.silu(reduce(cues))))
        if self.arm=="blind":
            # Keep the same parameter and gradient inventory in this control.
            values = values*0.
        g,b,h,c = values.unsqueeze(2).split(WIDTH,dim=-1)
        return 1.+g,.5*b,1.+h,.5*c

    def forward(self,dry,base,past,context,memory,*,export=False):
        if not export and (dry.ndim!=3 or memory.shape!=(dry.size(0),1+dry.size(-1)//H,VALUES)
                           or memory.dtype!=torch.float32 or memory.device!=self.window.device):
            raise ValueError("Expected prior and current GRU summaries for every hop")
        return self._refine(dry,base,past,context,self.condition(memory),export)


def original(peers,x,states,*,export=False):
    """Return one preceding GRU summary and one for every input hop."""
    before = last_layer(states)
    if export:
        # A one-hop graph already returns the current summaries as state.
        _,dry,base,after = source.original(peers,x,states,export=True)
        current = last_layer(after).unsqueeze(1)
    else:
        _,dry,base,after,components = source.original(peers,x,states,return_memory=True)
        current = torch.cat(components,dim=-1)
    return torch.cat((before[:,None],current),dim=1),dry,base,after


def render(peers,adapter,x,states,*,export=False):
    if not export:
        stream.check_state(peers,None,x,states[:13])
        if len(states)!=15:
            raise ValueError("Expected 13 original and two refinement states")
    memory,dry,base,after = original(peers,x,states,export=export)
    y,history,context = adapter(dry,base,*states[13:],memory,export=export)
    if export:
        context = context.reshape(1,*SHAPES[1])
    return y,(*after,history,context)


class StreamingRemix(stream.StreamingAdapter):
    additional_states = ("previous_estimates","previous_features")

    def __init__(self,peers,adapter):
        super().__init__(peers,adapter,inspect_adapter)

    def initial_state(self,batch):
        return (*stream.begin(self.peers,batch),*self.adapter.initial(batch))

    def forward(self,x,*states):
        return render(self.peers,self.adapter,x,states or self.initial_state(x.size(0)))


    def process_inline(self,x,*states):
        """Live entry point. Emit one full hop with 127 samples of alignment."""
        from .hop_remix_export import emit_inline
        if x.ndim!=3 or x.shape[1:]!=(2,H):
            raise ValueError("Use one 128-sample stereo block per live call")
        y,after = self(x,*states)
        return emit_inline(y,x,after),after
