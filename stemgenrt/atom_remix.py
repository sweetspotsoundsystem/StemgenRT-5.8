"""Learn a short waveform transform for stereo source redistribution.

The eight original waveforms remain the only signal inputs. The short
transform lives inside an emitted hop and never sees a new input hop.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from . import overlap_remix as bank, specialist_exchange_stream as stream

SCHEMA = "atom-source-remix-v1"
ARMS = ("local","joint","cosine")
SOURCES,H,RATE = bank.SOURCES,bank.H,bank.RATE
TAPS,L,CUES = bank.TAPS,bank.L,bank.CUES
INPUTS,HIDDEN,CONTEXT = bank.INPUTS,bank.HIDDEN,bank.CONTEXT
MESSAGE,PRIVATE = bank.MESSAGE,bank.PRIVATE
taper,limits,signals,route = bank.taper,bank.limits,bank.signals,bank.route
frames,flatten,link,original = bank.frames,bank.flatten,bank.link,bank.original
STRIDE,WIDTH,COUNT = 16,32,9
DEPTH,FEATURES = 8,12
CAP,EPS = .20,1.e-10


def specification(arm):
    if arm not in ARMS:
        raise ValueError("Unknown atom comparison")
    ref = bank.specification("local" if arm=="local" else "joint")
    transforms = 2*COUNT*(INPUTS+3)*WIDTH**2
    neural = 3*HIDDEN*INPUTS*WIDTH+COUNT*WIDTH*DEPTH*(FEATURES+3*INPUTS)
    routing = 2*COUNT*WIDTH*3*INPUTS
    return ref|dict(schema=SCHEMA,arm=arm,learn_analysis=arm!="cosine",learn_synthesis=True,
                    tile_samples=WIDTH,tile_count=COUNT,tile_stride=STRIDE,
                    atom_cap=CAP,atom_floor=EPS,atom_width=DEPTH,atom_features=FEATURES,
                    transform_macs=transforms,modulation_macs=neural,routing_macs=routing,
                    added_dense_macs_per_hop=ref["added_dense_macs_per_hop"]+transforms+neural+routing)


def cosine_basis():
    index = torch.arange(WIDTH,dtype=torch.float64)
    result = (2./WIDTH)**.5*torch.cos((math.pi/WIDTH)*index[:,None]*(index+.5))
    result[0] = WIDTH**-.5
    return result.float()


def sine_window():
    return torch.sin((math.pi/WIDTH)*(torch.arange(WIDTH,dtype=torch.float64)+.5)).float()


def edge():
    ramp = torch.sin((math.pi/16.)*torch.arange(8,dtype=torch.float64)).square()
    return torch.cat((ramp,torch.ones(H-16,dtype=ramp.dtype),ramp.flip(0))).float()


def analyze(x,analysis,window):
    """Use only samples from the same hop. Zero-extend half a tile on both edges."""
    groups = x.reshape(-1,INPUTS,2,H//STRIDE,STRIDE)
    zero = torch.zeros_like(groups[...,:1,:])
    pair = torch.cat((torch.cat((zero,groups),-2),torch.cat((groups,zero),-2)),-1)
    return F.linear(pair*window,analysis).permute(0,3,4,1,2)


def synthesize(coeff,synthesis,window):
    """Synthesis uses the same window. Each sample receives two contributions."""
    pieces = torch.matmul(coeff.permute(0,3,4,1,2),synthesis)*window
    return (pieces[...,:-1,STRIDE:]+pieces[...,1:,:STRIDE]).flatten(-2)


def evidence(coeff):
    """Eight stereo energies and four alignments with the sum of foreground and residual."""
    energy = coeff.square().mean(-1)
    mix = coeff[...,:4,:].sum(-2,keepdim=True)
    ref = mix.square().mean(-1)
    alignment = (coeff[...,:4,:]*mix).mean(-1)
    cosine = alignment/(torch.sqrt(ref+EPS)*torch.sqrt(energy[...,:4]+EPS))
    norm = energy[...,:4].mean((1,2,3),keepdim=True)
    return torch.cat((torch.log1p(16.*energy/(norm+EPS)),cosine),-1)


class AtomRemix(bank.OverlapRemix):
    """Learn one bank of normalized atoms and share coefficients across both ears."""
    def __init__(self,arm):
        specification(arm)
        super().__init__("local" if arm=="local" else "joint")
        self.arm = arm
        self.register_buffer("cosines",cosine_basis())
        self.register_buffer("smooth",sine_window())
        self.register_buffer("edge",edge())
        self.atoms = nn.Parameter(self.cosines.clone())
        self.features = nn.Linear(FEATURES,DEPTH)
        self.adjust = nn.Linear(DEPTH,3*INPUTS)
        self.static = nn.ModuleList(nn.Linear(HIDDEN,WIDTH*INPUTS) for _ in range(3))
        for layer in (*self.static,self.adjust):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def basis(self):
        vectors = self.atoms/torch.sqrt(self.atoms.square().sum(-1,keepdim=True).clamp_min(EPS))
        return (self.cosines if self.arm=="cosine" else vectors),vectors

    def motion(self,x,context,gate):
        if not torch.jit.is_tracing():
            if (x.ndim!=4 or x.shape[1:]!=(INPUTS,2,H) or x.size(0)<1
                    or context.shape!=(x.size(0),3,HIDDEN) or gate.shape!=(x.size(0),3)
                    or any(t.dtype!=torch.float32 or t.device!=self.atoms.device for t in (x,context,gate))):
                raise ValueError("Expected aligned carriers, context and activity")
        analysis,synthesis = self.basis()
        coeff = analyze(x,analysis,self.smooth)
        value = self.adjust(F.silu(self.features(evidence(coeff))))
        motion = value.reshape(-1,COUNT,WIDTH,3,INPUTS)
        fixed = torch.stack([layer(context[:,i]).reshape(-1,WIDTH,INPUTS)
                             for i,layer in enumerate(self.static)],dim=2)
        weights = CAP*torch.tanh(fixed[:,None]+motion)*gate[:,None,None,:,None]
        changed = torch.matmul(weights,coeff)
        return synthesize(changed,synthesis,self.smooth)*self.edge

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
            context.append(state)
            rows.append(raw.reshape(raw.size(0),raw.size(1),2,INPUTS,L))
        filters = torch.tanh(torch.stack(rows,dim=3))*self.scale
        filters = filters*gate[:,:,None,:,None,None]
        return filters.flatten(-2),torch.stack(context,dim=2),gate

    def forward(self,bands,dry,base):
        return self.estimate(bands,dry,base)[0]


def inspect_adapter(model,arm):
    if (type(model) is not AtomRemix or model.arm!=arm or model.routing!=route(arm)
            or len(model.filters)!=3 or any(k.out_features!=2*INPUTS*L for k in model.filters)
            or len(model.static)!=3 or any(k.out_features!=WIDTH*INPUTS for k in model.static)
            or model.atoms.shape!=(WIDTH,WIDTH) or model.features.weight.shape!=(DEPTH,FEATURES)
            or model.adjust.weight.shape!=(3*INPUTS,DEPTH)
            or not torch.equal(model.cosines.cpu(),cosine_basis())
            or not torch.equal(model.window.cpu(),taper()) or not torch.equal(model.scale.cpu(),limits())
            or not torch.equal(model.smooth.cpu(),sine_window()) or not torch.equal(model.edge.cpu(),edge())
            or any(t.dtype!=torch.float32 or not torch.isfinite(t).all() for t in model.parameters())):
        raise ValueError("Changed waveform transform")
    return dict(**specification(arm),parameters=sum(p.numel() for p in model.parameters()))


def correct(adapter,dry,base,past,weights,context,gate):
    proposal = bank.apply_filters(dry,base,past,weights,adapter.window)
    x = frames(base).reshape(-1,INPUTS,2,H)
    detail = adapter.motion(x,context.reshape(-1,3,HIDDEN),gate.reshape(-1,3))
    added = flatten(detail.reshape(dry.size(0),-1,3,2,H))
    return stream.combine(dry,(proposal[:,:3]+added).unbind(1))


def mix(adapter,bands,dry,base,past,previous):
    current,context,gate = adapter.estimate(bands,dry,base)
    weights = torch.cat((previous,current),dim=1)
    updated = correct(adapter,dry,base,past,weights,context,gate)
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
