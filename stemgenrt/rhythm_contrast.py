"""Transfer one stereo waveform between Drums and Bass on a frozen adaptive remix.

The paired correction cannot change their sum in real arithmetic. Both the
short carrier and the long evidence come from the original causal analysis.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

from . import adaptive_remix as parent, specialist_exchange_stream as stream

SCHEMA = "rhythm-contrast-v1"
H,RATE,SOURCES = parent.H,parent.RATE,parent.SOURCES
ARMS = ("local","joint","shuffle")
K,PARTIALS,STRIDE = 64,4,4
WIDTH,MESSAGE,HIDDEN = 24,8,32
# Sixteen long-spectrum features, two short powers, two cross-channel cues and bin number.
CUES = PARTIALS*STRIDE+5
LIMIT,KNEE,FLOOR = .32,.008,1.e-4
VALID = (11,13)
EDGES = parent.link.EDGES[:2]
WIDTHS = parent.link.WIDTHS[:2]


def specification(arm):
    if arm not in ARMS:
        raise ValueError("Unknown paired transfer")
    baseline = parent.specification("joint")
    projection = sum(n*w*WIDTH for n,w in zip(VALID,WIDTHS,strict=True))
    layers = 2*K*HIDDEN*(WIDTH+CUES+4)
    synthesis = 2*(2*K)*(2*H)
    extra = projection+layers+synthesis
    return dict(schema=SCHEMA,arm=arm,parent=baseline["schema"],parent_arm="joint",
                source_order=baseline["source_order"],rate=RATE,hop=H,graph_alignment=H,flush_hops=1,
                algorithmic_latency_samples=256,lookahead_added_samples=0,
                first_bin=1,last_bin=K,partials=PARTIALS,grid_per_bin=STRIDE,
                width=WIDTH,message=MESSAGE,hidden=HIDDEN,cues=CUES,max_mask=LIMIT,
                knee=KNEE,floor=FLOOR,transfer_messages=arm!="local",aligned_partials=arm!="shuffle",
                transfer_macs=extra,added_dense_macs_per_hop=baseline["added_dense_macs_per_hop"]+extra,
                state_floats=[*baseline["state_floats"],2*H],
                additional_state_floats=baseline["additional_state_floats"]+2*H,host_qualified=False)


def synthesis_basis():
    """Real inverse 1024-point transform for just bins 1..64 and samples 768..1023."""
    t = torch.arange(768,1024,dtype=torch.float64)
    k = torch.arange(1,K+1,dtype=torch.float64)
    phase = (2.*math.pi/1024.)*k[:,None]*t[None,:]
    return (torch.cat((phase.cos(),-phase.sin()),dim=0)/512.).float()


def bank():
    """Long-bin candidate frequencies. Each reads its first four integer harmonics."""
    fine = STRIDE*torch.arange(1,K+1)[:,None]+torch.arange(-2,2)[None,:]
    return (fine[...,None]*torch.arange(1,PARTIALS+1)).flatten()


def bands(i):
    return torch.tensor([j for j,(a,b) in enumerate(zip(EDGES[i],EDGES[i][1:]))
                         for k in range(a,b) if 0<k<=K],dtype=torch.long)


def tables():
    return dict(synthesis=synthesis_basis(),partials=bank(),drum=bands(0),bass=bands(1),
                shifted=torch.arange(K)^4,position=torch.arange(1,K+1,dtype=torch.float32)/K)


def observations(bands,dry,original,short,long,indices,*,export=False):
    """Keep only low features and current energy ratios. No estimated sample enters the next analysis."""
    if export:
        sr,si = short[...,0],short[...,1]
        lr,li = long[...,0],long[...,1]
    else:
        sr,si,lr,li = short.real,short.imag,long.real,long.imag
    carrier = torch.stack((sr[...,1:K+1],si[...,1:K+1]),dim=-1).permute(0,2,3,1,4)
    power = lr.square()+li.square()
    level = power.mean((1,3)).clamp_min(1.e-8)
    selected = power.mean(1).index_select(-1,indices)
    # Smooth at zero to keep quiet bins well conditioned on both export paths.
    hints = torch.log1p(selected/level[...,None]).reshape(level.size(0),-1,K,STRIDE,PARTIALS)
    mix = parent.frames(dry[:,None]).square().mean((2,3,4))
    activity = parent.frames(original[:,:2]).square().mean((3,4))/mix.clamp_min(1.e-12)[...,None]
    quiet = (activity.amin(2)-FLOOR).clamp_min(0.)
    gate = (quiet/(KNEE+quiet)).square()*(mix>1.e-12).to(dry.dtype)
    return bands[0][:,:,:VALID[0]],bands[1][:,:,:VALID[1]],carrier,hints,gate


def features(carrier,hints,select,position):
    # A control permutes the three upper partials in groups of eight short bins.
    upper = hints.index_select(2,select)[...,1:]
    harmonic = torch.cat((hints[...,:1],upper),dim=-1).flatten(-2)
    real,imag = carrier.unbind(-1)
    power = real.square()+imag.square()
    level = power.mean((2,3),keepdim=True).clamp_min(1.e-8)
    energy = torch.log1p(power/level)
    x,y = real.unbind(3)
    u,v = imag.unbind(3)
    norm = power.sum(-1)+level[...,0]*1.e-5+1.e-10
    stereo = torch.stack((2.*(x*y+u*v)/norm,2.*(u*y-x*v)/norm,
                          torch.ones_like(x)*position),-1)
    return torch.cat((harmonic,energy,stereo),-1)


class Transfer(nn.Module):
    """One matched pair of readouts. The optimizer sees only these parameters."""
    def __init__(self,arm):
        super().__init__()
        specification(arm)
        self.arm = arm
        for key,value in tables().items():
            self.register_buffer(key,value)
        self.register_buffer("identity",torch.arange(K))
        self.first = nn.ModuleList(nn.Linear(n,WIDTH) for n in WIDTHS)
        self.read = nn.ModuleList(nn.Linear(WIDTH+CUES,HIDDEN) for _ in range(2))
        self.write = nn.ModuleList(nn.Linear(HIDDEN,4) for _ in range(2))
        for layer in self.write:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def initial(self,batch):
        return self.position.new_zeros(batch,2,H)

    def check(self,rows):
        if len(rows)!=5 or rows[0].ndim!=4:
            raise ValueError("Missing short or long analysis inputs")
        b,t = rows[0].shape[:2]
        dims = [(b,t,n,w) for n,w in zip(VALID,WIDTHS,strict=True)]
        dims.extend(((b,t,K,2,2),(b,t,K,STRIDE,PARTIALS),(b,t)))
        if (min(b,t)<=0 or any(v.shape!=d or v.dtype!=torch.float32 or v.device!=self.position.device
                                for v,d in zip(rows,dims,strict=True))):
            raise ValueError("Invalid matched transfer inputs")

    def forward(self,rows):
        if not torch.jit.is_tracing():
            self.check(rows)
        drums,bass,carrier,hints,gate = rows
        which = self.shifted if self.arm=="shuffle" else self.identity
        cues = features(carrier,hints,which,self.position)
        private = []
        for signal,layer,index in zip((drums,bass),self.first,(self.drum,self.bass),strict=True):
            z = signal/torch.sqrt(signal.square().mean(-1,keepdim=True)+1.e-6)
            private.append(F.silu(layer(z)).index_select(2,index))
        masks = []
        for j,own in enumerate(private):
            peer = private[j if self.arm=="local" else 1-j]
            code = torch.cat((own[...,:WIDTH-MESSAGE],peer[...,WIDTH-MESSAGE:],cues),-1)
            masks.append(self.write[j](F.silu(self.read[j](code))))
        mask = LIMIT*torch.tanh(.5*(masks[0]-masks[1]))*gate[...,None,None]
        gain,angle = mask.reshape(mask.size(0),mask.size(1),K,2,2).unbind(-1)
        a,b = carrier.unbind(-1)
        real,imag = gain*a-angle*b,gain*b+angle*a
        return torch.cat((real,imag),dim=2).transpose(2,3)@self.synthesis


def overlap(frames,tail,synthesis):
    windowed = frames*synthesis.spectral_window
    past = torch.cat((tail[:,None],windowed[:,:-1,:,H:]),dim=1)
    delta = (windowed[...,:H]+past)/synthesis.spectral_denominator
    return delta.transpose(1,2).flatten(-2),windowed[:,-1,:,H:].contiguous()


def transfer(dry,prior,delta):
    d,b,v = prior[:,0],prior[:,1],prior[:,2]
    return stream.combine(dry,(d+delta,b-delta,v))


def inspect_head(head,arm):
    if (type(head) is not Transfer or head.arm!=arm or arm not in ARMS
            or any(v.device!=head.position.device or v.dtype!=torch.float32 or not torch.isfinite(v).all()
                   for v in head.parameters())):
        raise ValueError("Changed contrast head")
    expected = tables()|dict(identity=torch.arange(K))
    buffers = dict(head.named_buffers())
    if (set(buffers)!=set(expected) or any(b.dtype!=expected[k].dtype or b.device!=head.position.device
            or not torch.equal(b.cpu(),expected[k]) for k,b in buffers.items())):
        raise ValueError("Changed harmonic basis or mapping")
    return dict(**specification(arm),parameters=sum(v.numel() for v in head.parameters()))


class RhythmContrast(nn.Module):
    def __init__(self,filters,head):
        super().__init__()
        self.arm = head.arm
        self.filters,self.head = filters,head
        inspect_adapter(self,self.arm)

    def initial(self,batch):
        return (*self.filters.initial(batch),self.head.initial(batch))


def inspect_adapter(value,arm):
    if (type(value) is not RhythmContrast or value.arm!=arm or value.filters.arm!="joint"
            or value.filters.training or any(s.requires_grad for s in value.filters.parameters())
            or value.filters.window.device!=value.head.position.device):
        raise ValueError("Expected a frozen joint filter and paired correction")
    a = parent.inspect_adapter(value.filters,"joint")
    b = inspect_head(value.head,arm)
    return b|dict(transfer_parameters=b["parameters"],frozen_filter_parameters=a["parameters"],
                  parameters=a["parameters"]+b["parameters"])


def original(peers,x,states,indices,*,export=False):
    bands,short,wave,later,long = stream.analyze(peers,x,states,export=export,return_long=True)
    raw,tails = stream.decode(peers,bands,short,wave,(states[3],states[8],states[12]),export=export)
    after = (*later[:3],tails[0],*later[4:8],tails[1],*later[9:12],tails[2])
    dry = states[0][...,-H:] if export else torch.cat((states[0][...,-H:],x),-1)[...,:x.size(-1)]
    base = stream.combine(dry,raw)
    rows = observations(bands,dry,base,short,long,indices,export=export)
    return bands,dry,base,after,rows


def render(peers,adapter,x,states,*,export=False):
    if not export:
        stream.check_state(peers,None,x,states[:13])
        b = x.size(0)
        if (len(states)!=16 or states[13].shape!=(b,4,2,H) or states[14].shape!=(b,1,2,3,4*parent.L)
                or states[15].shape!=(b,2,H)
                or any(t.device!=x.device or t.dtype!=x.dtype for t in states[13:])):
            raise ValueError("Expected preceding samples, filter coefficients and one contrast tail")
    bands,dry,raw,nxt,rows = original(peers,x,states,adapter.head.partials,export=export)
    prior,last,weights = parent.mix(adapter.filters,bands,dry,raw,*states[13:15])
    delta,tail = overlap(adapter.head(rows),states[15],peers[SOURCES[0]].synthesis)
    return transfer(dry,prior,delta),(*nxt,last,weights,tail)


class StreamingContrast(stream.StreamingAdapter):
    additional_states = ("prior_sources","prior_filters","contrast_tail")

    def __init__(self,peers,adapter):
        super().__init__(peers,adapter,inspect_adapter)

    def initial_state(self,batch):
        return (*stream.begin(self.peers,batch),*self.adapter.initial(batch))

    def forward(self,x,*states):
        return render(self.peers,self.adapter,x,states or self.initial_state(x.size(0)))
