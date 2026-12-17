"""Combine a complex spectral transfer with mid-side filters from the current workers."""
import torch
from torch import nn
from torch.nn import functional as F

from . import adaptive_remix as filters, hop_remix as short, worker_remix as worker
from . import specialist_exchange_stream as stream

SCHEMA = "hybrid-source-remix-v1"
ARMS = ("local","joint","spectral")
SOURCES,H,RATE = short.SOURCES,short.H,short.RATE
SIZE,BANDS,HISTORY,WIDTH = short.SIZE,short.BANDS,short.HISTORY,short.WIDTH
bank,source,balls,ceiling = short.bank,short.source,short.balls,short.ceiling
SHAPES,LAYERS,LIMIT = short.SHAPES,short.LAYERS,short.LIMIT
frames,flatten,protect = short.frames,short.flatten,short.protect
GLOBAL,WIDTHS,VALUES = worker.GLOBAL,worker.WIDTHS,worker.VALUES
last_layer,original = worker.last_layer,worker.original

# Positive offsets select later samples within the known three-hop span.
TAPS = tuple(-i for i in reversed(filters.TAPS[1:]))+filters.TAPS
INPUTS = 4*len(TAPS)
HIDDEN = 96
PROJECTION = ((VALUES,HIDDEN),(HIDDEN,2*3*INPUTS))


def constants():
    limit = filters.limits()
    scale = torch.cat((limit[1:].flip(0),limit),0).repeat(4)
    return short.constants()|dict(scale=scale,crossfade=filters.taper())


def specification(arm):
    if arm not in ARMS:
        raise ValueError("Unknown hybrid comparison")
    spec = short.specification("local" if arm=="local" else "joint")
    # Two reads and two filter banks, including both endpoint contributions.
    macs = 2*sum(i*o for i,o in PROJECTION)+2*2*3*(INPUTS+1)*H
    size = sum((i+1)*o for i,o in PROJECTION)
    return spec|dict(schema=SCHEMA,arm=arm,parameters=spec["parameters"]+size,
                     added_dense_macs_per_hop=spec["added_dense_macs_per_hop"]+macs,
                     worker_states=list(GLOBAL),worker_widths=list(WIDTHS),
                     filter_layers=[list(t) for t in PROJECTION],filter_offsets=list(TAPS),
                     filter_endpoints=2,filter_inputs=4,filter_modes=["mid","side"],
                     waveform_transfer=arm!="spectral",waveform_macs=macs,
                     inline_function="emit_inline",extra_queue_samples=0,
                     inline_alignment_samples=H-1,inline_delay_samples=2*H-1)


def inspect_adapter(model,arm):
    info = specification(arm)
    if (type(model) is not HybridRemix or model.arm!=arm
            or len(model.layers)!=len(LAYERS) or len(model.projection)!=len(PROJECTION)
            or any(type(m) is not nn.Linear or (m.in_features,m.out_features)!=shape
                   for m,shape in zip((*model.layers,*model.projection),LAYERS+PROJECTION,strict=True))
            or any(t.dtype!=torch.float32 or not torch.isfinite(t).all() for t in model.parameters())
            or sum(p.numel() for p in model.parameters())!=info["parameters"]
            or any(getattr(model,k).dtype!=v.dtype or not torch.equal(getattr(model,k).cpu(),v)
                   for k,v in constants().items())):
        raise ValueError("Changed hybrid transfer")
    return info


class HybridRemix(short.HopRemix):
    """Use each worker summary for one filter endpoint shared by consecutive hops."""
    def __init__(self,arm):
        specification(arm)
        super().__init__("local" if arm=="local" else "joint")
        self.arm = arm
        c = constants()
        for key in ("scale","crossfade"):
            self.register_buffer(key,c[key],persistent=False)
        self.projection = nn.ModuleList(nn.Linear(i,o) for i,o in PROJECTION)
        nn.init.zeros_(self.projection[-1].weight)
        nn.init.zeros_(self.projection[-1].bias)

    def coefficients(self,memory):
        read,write = self.projection
        values = torch.tanh(write(F.silu(read(memory))))
        if self.arm=="spectral":
            values = values*0.
        return values.reshape(memory.size(0),memory.size(1),2,3,INPUTS)*self.scale

    def motion(self,previous,current,pending,gate,coeff):
        """Only partial contributions from the current call enter the last 128 positions."""
        span = torch.cat((previous,current,pending),-1)
        left,right = span.unbind(3)
        modes = .5*torch.stack((left+right,left-right),2)
        taps = torch.stack([modes[...,H+j:2*H+j] for j in TAPS],4).flatten(3,4)
        both = torch.cat((coeff[:,:-1],coeff[:,1:]),3)
        proposals = torch.matmul(both,taps)
        filtered = proposals[:,:,:,:3]*(1.-self.crossfade)+proposals[:,:,:,3:]*self.crossfade
        mid,side = filtered.unbind(2)
        return torch.stack((mid+side,mid-side),3)*gate[...,None,None]

    def forward(self,dry,base,past,context,memory,*,export=False):
        if not export and (dry.ndim!=3 or memory.shape!=(dry.size(0),1+dry.size(-1)//H,VALUES)
                           or memory.dtype!=torch.float32 or memory.device!=self.window.device):
            raise ValueError("Expected prior and current GRU summaries for every hop")
        return self._refine(dry,base,past,context,None,export,
                            waveform=(self.motion,self.coefficients(memory)))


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
