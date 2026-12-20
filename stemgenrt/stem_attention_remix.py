"""Compare four stem estimates in each band of one live stereo block."""
import torch
from torch import nn
from torch.nn import functional as F

from . import hop_remix as short, worker_remix as worker
from . import specialist_exchange_stream as stream

SCHEMA = "stem-attention-source-remix-v1"
ARMS = ("local","joint","strict")
SOURCES,H,RATE = short.SOURCES,short.H,short.RATE
SIZE,BANDS,HISTORY,WIDTH = short.SIZE,short.BANDS,short.HISTORY,short.WIDTH
SHAPES,LAYERS,LIMIT = short.SHAPES,short.LAYERS,short.LIMIT
bank,source,balls,ceiling = short.bank,short.source,short.balls,short.ceiling
frames,flatten,protect = short.frames,short.flatten,short.protect
GLOBAL,WIDTHS,VALUES = worker.GLOBAL,worker.WIDTHS,worker.VALUES
last_layer,original = worker.last_layer,worker.original

STEMS,KEY,VALUE = 4,4,8
TOKEN = 2*KEY+VALUE
# One global projection per worker, one local projection per stem, then combine.
PROJECTION = (tuple((2*w,TOKEN) for w in WIDTHS)
              + ((WIDTH+4,TOKEN),)*STEMS + ((STEMS*VALUE,WIDTH),))


def power_rule(arm):
    if arm not in ARMS:
        raise ValueError("Unknown stem attention comparison")
    return "local" if arm=="strict" else "joint"


def constants():
    return short.constants()|dict(self_only=torch.eye(STEMS,dtype=torch.bool))


def specification(arm):
    spec = short.specification(power_rule(arm))
    extra = sum((i+1)*o for i,o in PROJECTION)
    global_macs = sum(i*o for i,o in PROJECTION[:3])
    per_band = sum(i*o for i,o in PROJECTION[3:])+STEMS*STEMS*(KEY+VALUE)
    return spec|dict(schema=SCHEMA,arm=arm,parameters=spec["parameters"]+extra,
                     added_dense_macs_per_hop=spec["added_dense_macs_per_hop"]+global_macs+BANDS*per_band,
                     worker_states=list(GLOBAL),worker_widths=list(WIDTHS),worker_differences=True,
                     projection_layers=[list(t) for t in PROJECTION],sources=[*SOURCES,"other"],
                     attention_key=KEY,attention_value=VALUE,attention_slots=STEMS,zero_option=True,
                     attention_axis="stems",cross_stem_attention=arm!="local",
                     graph_alignment_samples=H-1,algorithmic_latency_samples=2*H-1,
                     inline_alignment_samples=H-1,inline_delay_samples=2*H-1,
                     acquisition_samples=H,discard_initial_samples=H-1,
                     embedded_inline_output=True,inline_function=None,host_postprocessing=False,
                     extra_queue_samples=0)


def inspect_adapter(model,arm):
    info = specification(arm)
    if (type(model) is not StemAttentionRemix or model.arm!=arm
            or len(model.layers)!=len(LAYERS) or len(model.projection)!=len(PROJECTION)
            or any(type(m) is not nn.Linear or (m.in_features,m.out_features)!=shape or m.bias is None
                   for m,shape in zip((*model.layers,*model.projection),LAYERS+PROJECTION,strict=True))
            or any(t.dtype!=torch.float32 or not torch.isfinite(t).all() for t in model.parameters())
            or sum(p.numel() for p in model.parameters())!=info["parameters"]
            or any(getattr(model,k).dtype!=v.dtype or not torch.equal(getattr(model,k).cpu(),v)
                   for k,v in constants().items())):
        raise ValueError("Changed stem attention transfer")
    return info


def bounded(x):
    """Scale each query or key independently, including completely silent bands."""
    return x*torch.rsqrt(1.+x.square().mean(-1,keepdim=True))


def attend(tokens,self_only=None):
    """The two final dimensions are stem and feature. No temporal attention."""
    q,k,v = tokens.split((KEY,KEY,VALUE),dim=-1)
    logits = .5*torch.matmul(bounded(q),bounded(k).transpose(-1,-2))
    if self_only is not None:
        logits = torch.where(self_only,logits,-1.e4)
    # A real zero option also keeps queries and keys useful in the local arm.
    weights = torch.softmax(torch.cat([logits,torch.zeros_like(logits[...,:1])],-1),dim=-1)
    values = torch.tanh(v)
    return values+torch.matmul(weights[...,:STEMS],values),weights


class StemAttentionRemix(short.HopRemix):
    """Read common band context and separate worker summaries before decoding."""
    def __init__(self,arm):
        super().__init__(power_rule(arm))
        self.arm = arm
        self.projection = nn.ModuleList(nn.Linear(i,o) for i,o in PROJECTION)
        self.register_buffer("self_only",constants()["self_only"],persistent=False)

    def condition(self,memory):
        # No fourth worker. Other gets its evidence from the residual spectrum.
        previous = memory[:,:-1].split(WIDTHS,dim=-1)
        current = memory[:,1:].split(WIDTHS,dim=-1)
        return tuple(self.projection[i](torch.cat((v,v-previous[i]),dim=-1)).unsqueeze(2)
                     for i,v in enumerate(current))

    def tokens(self,h,features,cues):
        rows = []
        for i in range(STEMS):
            # hop_spectrum.analyze gives density, log power, side ratio
            # and whole-frame share in these four groups of four.
            local = [features[...,offset+i:offset+i+1] for offset in (0,4,8,24)]
            row = self.projection[3+i](torch.cat([h,*local],dim=-1))
            rows.append(row+cues[i] if i<3 else row)
        return torch.stack(rows,dim=-2)

    def messages(self,tokens):
        return attend(tokens,self.self_only if self.arm=="local" else None)[0]

    def weights(self,features,past,*,modulation):
        h,history = short.encode_bands(self.layers,features,past)
        tokens = self.tokens(h,features,modulation)
        messages = self.messages(tokens)
        adapted = h+torch.tanh(self.projection[-1](messages.flatten(-2)))
        return short.decode_bands(self.layers,adapted),history

    def forward(self,dry,base,past,context,memory,*,export=False):
        if not export and (dry.ndim!=3 or memory.shape!=(dry.size(0),1+dry.size(-1)//H,VALUES)
                           or memory.dtype!=torch.float32 or memory.device!=self.window.device):
            raise ValueError("Expected prior and current GRU summaries for every hop")
        return self._refine(dry,base,past,context,self.condition(memory),export,
                            power_arm=power_rule(self.arm))


def render(peers,adapter,x,states,*,export=False):
    """Synthesis coordinates for supervision, equivalence checks and inline assembly."""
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
