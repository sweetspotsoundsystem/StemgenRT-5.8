"""Read frequency-specific recurrent states inside the current stereo call."""
import torch
from torch import nn
from torch.nn import functional as F

from . import stem_attention_remix as base
from . import specialist_exchange as native
from . import specialist_exchange_stream as stream

SCHEMA = "band-state-source-remix-v1"
ARMS,SOURCES,H,RATE = base.ARMS,base.SOURCES,base.H,base.RATE
SHAPES,LAYERS,LIMIT = base.SHAPES,base.LAYERS,base.LIMIT
SIZE,BANDS,HISTORY,WIDTH = base.SIZE,base.BANDS,base.HISTORY,base.WIDTH
frames,flatten,protect = base.frames,base.flatten,base.protect
bank,source,balls,ceiling = base.bank,base.source,base.balls,base.ceiling
GLOBAL,WIDTHS,PROJECTION = base.GLOBAL,base.WIDTHS,base.PROJECTION
TOKEN,STEMS,KEY,VALUE = base.TOKEN,base.STEMS,base.KEY,base.VALUE
LOCAL = (1,6,10)
SIZES = tuple(b*w for b,w in zip(native.BANDS,native.WIDTHS,strict=True))
VALUES = base.VALUES+sum(SIZES)
power_rule,attend = base.power_rule,base.attend


def routing(edges,*,rotate):
    """Average the worker bands touched by the analysis bins of each output band.

    Bin k of the 512-point correction coincides with bin 2k of the
    1,024-point worker. The neighboring odd bins get half weight.
    The same fixed geometry is used on every channel and hop.
    """
    mapping = torch.zeros(BANDS,len(edges)-1)
    first = 0
    for i in range(BANDS):
        width = bank.WIDTHS[i//bank.GROUPS]
        for k in range(first,first+width):
            for freq,weight in ((2*k-1,1),(2*k,2),(2*k+1,1)):
                if freq>=0:
                    j = next(j for j,end in enumerate(edges[1:]) if end>freq)
                    mapping[i,j] += weight
        first += width
    if first!=bank.LOW or edges[0]!=0 or edges[-1]!=513 or mapping.min()<0:
        raise ValueError("Unexpected frequency geometry")
    mapping = mapping/mapping.sum(1,keepdim=True)
    return mapping.roll(BANDS//2,0) if rotate else mapping


def constants(arm):
    power_rule(arm)
    return base.constants()|{f"route_{i}":routing(e,rotate=arm=="local")
                             for i,e in enumerate(native.EDGES)}


def specification(arm):
    info = base.specification(arm)
    local_macs = sum(SIZES)*TOKEN
    mapping_macs = sum(native.BANDS)*BANDS*TOKEN
    return info|dict(schema=SCHEMA,cross_stem_attention=True,
        parameters=info["parameters"]+sum(native.WIDTHS)*TOKEN,
        added_dense_macs_per_hop=info["added_dense_macs_per_hop"]+local_macs+mapping_macs,
        local_projections=[[w,TOKEN] for w in native.WIDTHS],local_bias=False,
        local_states=list(LOCAL),local_widths=list(native.WIDTHS),local_bands=list(native.BANDS),
        local_state_layer=-1,local_state_values=sum(SIZES),local_state_differences=False,
        route_shift_bands=BANDS//2 if arm=="local" else 0,
        local_route="current-call-frequency-overlap-v1",route_dense_macs=mapping_macs)


def inspect_adapter(net,arm):
    spec = specification(arm)
    if (type(net) is not BandStateRemix or net.arm!=arm
            or len(net.layers)!=len(LAYERS) or len(net.projection)!=len(PROJECTION) or len(net.local)!=3
            or any(type(m) is not nn.Linear or (m.in_features,m.out_features)!=shape or m.bias is None
                   for m,shape in zip((*net.layers,*net.projection),LAYERS+PROJECTION,strict=True))
            or any(type(m) is not nn.Linear or (m.in_features,m.out_features)!=(w,TOKEN) or m.bias is not None
                   for m,w in zip(net.local,native.WIDTHS,strict=True))
            or any(t.dtype!=torch.float32 or not torch.isfinite(t).all() for t in net.parameters())
            or sum(p.numel() for p in net.parameters())!=spec["parameters"]
            or any(getattr(net,k).dtype!=v.dtype or not torch.equal(getattr(net,k).cpu(),v)
                   for k,v in constants(arm).items())):
        raise ValueError("Changed worker state transfer")
    return spec


def last_layer(states):
    """Concatenate the existing final global and per-band states in worker order."""
    main = base.last_layer(states)
    local = [states[j][-1].reshape(main.size(0),w) for j,w in zip(LOCAL,SIZES,strict=True)]
    return torch.cat((main,*local),-1)


def original(peers,x,states,*,export=False,exchange=None):
    """Match the returned state in both the many-hop and deployment paths."""
    before = last_layer(states)
    if export:
        _,dry,estimates,after = source.original(peers,x,states,export=True,exchange=exchange)
        now = last_layer(after).unsqueeze(1)
    else:
        _,dry,estimates,after,summary,local = source.original(
            peers,x,states,return_memory=True,return_local=True,exchange=exchange)
        now = torch.cat((*summary,*(v.flatten(2) for v in local)),-1)
    return torch.cat((before[:,None],now),1),dry,estimates,after


class BandStateRemix(base.StemAttentionRemix):
    """Add current local worker projections to the existing global projections."""
    def __init__(self,arm):
        super().__init__(arm)
        self.local = nn.ModuleList(nn.Linear(w,TOKEN,bias=False) for w in native.WIDTHS)
        for i,(layer,edges) in enumerate(zip(self.local,native.EDGES,strict=True)):
            nn.init.zeros_(layer.weight)
            self.register_buffer(f"route_{i}",routing(edges,rotate=arm=="local"),persistent=False)

    def condition(self,memory):
        common = super().condition(memory[...,:base.VALUES])
        local = memory[:,1:,base.VALUES:].split(SIZES,dim=-1)
        rows = []
        for i,layer in enumerate(self.local):
            state = local[i].reshape(*local[i].shape[:2],native.BANDS[i],native.WIDTHS[i])
            route = getattr(self,f"route_{i}")
            rows.append(common[i]+torch.matmul(route,layer(state)))
        return tuple(rows)

    def messages(self,tokens):
        return base.attend(tokens,None)[0]

    def forward(self,dry,base_audio,past,context,memory,*,export=False):
        if not export and (dry.ndim!=3 or memory.shape!=(dry.size(0),1+dry.size(-1)//H,VALUES)
                           or memory.dtype!=torch.float32 or memory.device!=self.window.device):
            raise ValueError("Expected complete global and local worker state sequences")
        return self._refine(dry,base_audio,past,context,self.condition(memory),export,
                            power_arm=power_rule(self.arm))


def render(peers,adapter,x,states,*,export=False,exchange=None):
    """Synthesis coordinates for supervision, equivalence checks and inline assembly."""
    if not export:
        stream.check_state(peers,None,x,states[:13])
        if len(states)!=15:
            raise ValueError("Expected 13 original and two refinement states")
    memory,dry,base,after = original(peers,x,states,export=export,exchange=exchange)
    y,history,context = adapter(dry,base,*states[13:],memory,export=export)
    if export:
        context = context.reshape(1,*SHAPES[1])
    return y,(*after,history,context)


class StreamingRemix(stream.StreamingAdapter):
    additional_states = ("previous_estimates","previous_features")
    graph_alignment_samples = H-1
    algorithmic_latency_samples = 2*H-1

    def __init__(self,peers,adapter):
        from .hop_remix_export import check_inline
        super().__init__(peers,adapter,inspect_adapter)
        check_inline(self)

    def initial_state(self,batch):
        return (*stream.begin(self.peers,batch),*self.adapter.initial(batch))

    def forward(self,x,*states):
        """Emit aligned blocks. The last sample comes from this call's worker states."""
        from .hop_remix_export import emit_inline
        y,after = render(self.peers,self.adapter,x,states or self.initial_state(x.size(0)))
        last = emit_inline(y[...,-H:],x[...,-H:],after)
        if x.size(-1)==H:
            return last,after
        return torch.cat((y[...,1:1-H],last),dim=-1),after

    def process_inline(self,x,*states):
        """Live entry point. Exactly one 128-sample call, with no postprocessing."""
        if x.ndim!=3 or x.shape[1:]!=(2,H):
            raise ValueError("Use one 128-sample stereo block per live call")
        return self(x,*states)

    @torch.inference_mode()
    def separate(self,x,block=32768):
        if type(block) is not int or block<H or block%H or x.ndim!=3 or x.shape[1]!=2 or x.size(-1)<1:
            raise ValueError("Expected a nonempty stereo recording and aligned block")
        n = x.size(-1)
        state = self.initial_state(x.size(0))
        parts = []
        for segment in F.pad(x,(0,(-n)%H+H)).split(block,dim=-1):
            y,state = self(segment,*state)
            parts.append(y)
        return torch.cat(parts,dim=-1)[...,H-1:n+H-1]
