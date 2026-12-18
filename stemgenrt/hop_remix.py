"""Refine one live hop using past estimates and the current call's pending decoder tails."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from . import hop_spectrum as bank, preview_remix as source
from . import credit_limits as balls, foreground_ceiling as ceiling
from . import specialist_exchange_stream as stream

SCHEMA = "hop-source-remix-v1"
ARMS = ("local","joint","trailing")
SOURCES,H,RATE = source.SOURCES,source.H,source.RATE
SIZE,BANDS,HISTORY,WIDTH = bank.SIZE,bank.BANDS,6,24
SHAPES = ((4,2,2*H),(HISTORY,BANDS,WIDTH))
LAYERS = ((bank.CHANNELS,WIDTH),(3*WIDTH,WIDTH),(7*WIDTH,WIDTH),
          (2*WIDTH,WIDTH),(5*WIDTH,WIDTH),(WIDTH,24))
LIMIT = .60
frames,flatten,original = source.frames,source.flatten,source.original


def specification(arm):
    if arm not in ARMS:
        raise ValueError("Unknown live transfer")
    state = [math.prod(s) for s in SHAPES]
    dense = sum(i*o for i,o in LAYERS)
    transfer = 4*2*3*4*bank.LOW
    return dict(schema=SCHEMA,arm=arm,parameters=sum((i+1)*o for i,o in LAYERS),
                sample_rate=RATE,hop_samples=H,graph_alignment_samples=H,flush_hops=1,
                algorithmic_latency_samples=2*H,lookahead_added_samples=0,live_input=True,
                file_playback=False,requires_completed_stems=False,added_buffer_samples=0,
                pending_samples=0 if arm=="trailing" else H,previous_samples=2*H,
                offsets=list(range(-HISTORY,1)),bands=BANDS,fft_size=SIZE,width=WIDTH,
                limit=LIMIT,edge_samples=balls.edges.EDGE,rounding_db=balls.ROUND_DB,
                max_power_ratio=1. if arm=="local" else 2.,max_solo_ratio=1.,
                state_floats=state,additional_state_floats=sum(state),
                added_dense_macs_per_hop=dense*BANDS+transfer,
                forward_ffts=8,inverse_ffts=6)


def constants():
    """Only the emitted region is flat. Never divide by a small window."""
    t = torch.arange(2*H,dtype=torch.float64)
    left = .5-.5*torch.cos(t*math.pi/(2*H))
    right = .5+.5*torch.cos((t[:H]+1.)*math.pi/H)
    window = torch.cat((left,torch.ones(H),right)).float()
    return dict(window=window,edges=balls.edge_weights(),coordinates=bank.coordinates(),
                pairs=torch.tensor(bank.PAIRS,dtype=torch.long))


def inspect_adapter(model,arm):
    config = specification(arm)
    if (type(model) is not HopRemix or model.arm!=arm or len(model.layers)!=len(LAYERS)
            or any(type(m) is not nn.Linear or (m.in_features,m.out_features)!=shape
                   for m,shape in zip(model.layers,LAYERS,strict=True))
            or any(t.dtype!=torch.float32 or not torch.isfinite(t).all() for t in model.parameters())
            or sum(p.numel() for p in model.parameters())!=config["parameters"]
            or any(getattr(model,k).dtype!=v.dtype or not torch.equal(getattr(model,k).cpu(),v)
                   for k,v in constants().items())):
        raise ValueError("Changed live transfer")
    return config


def neighborhood(x,radius):
    """Slice a frequency context with zero at either edge."""
    size = x.size(2)
    pad = max(radius)
    padded = F.pad(x,(0,0,pad,pad))
    return torch.cat([padded[:,:,j+pad:j+pad+size] for j in radius],-1)


def fft(audio,export):
    if export:
        from .hop_remix_export import Spectrum
        z = Spectrum.apply(audio.reshape(-1,SIZE))
        return z[:,:bank.LOW].reshape(*audio.shape[:-1],bank.LOW,2)
    z = torch.fft.rfft(audio,n=SIZE,dim=-1)
    return torch.view_as_real(z[...,:bank.LOW])


def inverse(z,export):
    if export:
        from .hop_remix_export import Waveform
        v = Waveform.apply(z.reshape(-1,bank.LOW,2))
        return v.reshape(*z.shape[:-2],SIZE)
    return torch.fft.irfft(torch.view_as_complex(z.contiguous()),n=SIZE,dim=-1)


def protect(dry,old,proposal,weight,arm):
    """Constrain the current stereo hop, then verify both distances after the edge taper."""
    p,x = frames(old).contiguous(),frames(dry[:,None]).contiguous()
    q = frames(proposal).contiguous()
    extra = 0. if arm=="local" else 1.
    z = ceiling.project(x,p,q,weight,extra)
    y = p+weight*(z-p)
    before,after = balls.energies(p,x),balls.energies(y,x)
    ok = ((after[...,0]<=(1.+balls.ROUND)*(1.+extra)*before[...,0])
          & (after[...,1]<=(1.+balls.ROUND)*before[...,1]))
    return flatten(torch.where(ok[...,None,None],y,p))


def validate(dry,base,past,context,device):
    if (dry.ndim!=3 or dry.size(1)!=2 or min(dry.shape)<1 or dry.size(-1)%H
            or base.shape!=(dry.size(0),8,2,dry.size(-1))
            or past.shape!=(dry.size(0),*SHAPES[0]) or context.shape!=(dry.size(0),*SHAPES[1])
            or any(t.dtype!=torch.float32 or t.device!=device for t in (dry,base,past,context))):
        raise ValueError("Expected full hops, current decoder outputs and two past-state tensors")


def encode_bands(layers,features,past,*,modulation=None):
    """Return current contextual features and the unmodified causal history."""
    first,near,temporal,merge,_,_ = layers
    n = features.size(1)
    x = F.silu(first(features))
    if modulation is not None:
        x = x*modulation[0]+modulation[1]
    x = x+F.silu(near(neighborhood(x,(-1,0,1))))
    history = torch.cat((past,x),1)
    taps = torch.cat([history[:,j:j+n] for j in range(HISTORY+1)],-1)
    time = F.silu(temporal(taps))
    h = x+F.silu(merge(torch.cat((x,time),-1)))
    if modulation is not None:
        h = h*modulation[2]+modulation[3]
    return h,history[:,n:].contiguous()


def decode_bands(layers,h):
    """Decode the contextual features using the last two projections."""
    wide,out = layers[-2],layers[-1]
    h = h+F.silu(wide(neighborhood(h,(-5,-2,0,2,5))))
    return LIMIT*torch.tanh(out(h))


class HopRemix(nn.Module):
    """Each output depends only on observations through the corresponding input call."""
    def __init__(self,arm):
        super().__init__()
        specification(arm)
        self.arm = arm
        for name,value in constants().items():
            self.register_buffer(name,value,persistent=False)
        self.layers = nn.ModuleList(nn.Linear(i,o) for i,o in LAYERS)
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def initial(self,batch):
        if type(batch) is not int or batch<=0:
            raise ValueError("Expected a positive stream count")
        return tuple(self.window.new_zeros(batch,*s) for s in SHAPES)

    def weights(self,features,past,*,modulation=None):
        h,history = encode_bands(self.layers,features,past,modulation=modulation)
        return decode_bands(self.layers,h),history

    def forward(self,dry,base,past,context,*,export=False):
        return self._refine(dry,base,past,context,None,export)

    def _refine(self,dry,base,past,context,modulation,export,*,waveform=None,power_arm=None):
        if not export:
            validate(dry,base,past,context,self.window.device)
        # 'current' has just been emitted by the three originals. The pending
        # values are partial synthesis terms computed from this same call.
        current = base[:,:4]
        sequence = torch.cat((past,current),-1)
        n = dry.size(-1)
        before = [frames(sequence[...,i*H:i*H+n]) for i in range(2)]
        present = frames(current)
        if self.arm=="trailing":
            pending = torch.zeros_like(present)
        else:
            pending = source.cap_preview(present,frames(base[:,4:]))
        audio = torch.cat((*before,present,pending),dim=-1)*self.window
        z = fft(audio,export).permute(0,1,4,2,3,5)
        features,gate = bank.analyze(z,self.coordinates,self.pairs)
        weights,after = self.weights(features,context,modulation=modulation)
        change = inverse(bank.transfer(z,weights,gate),export)[...,2*H:3*H]
        primary = current[:,:3]
        proposal = primary+flatten(change)
        if waveform is not None:
            transform,coefficients = waveform
            proposal = proposal+flatten(transform(before[1],present,pending,gate,coefficients))
        rule = self.arm if power_arm is None else power_arm
        limited = protect(dry,primary,proposal,self.edges,rule)
        result = stream.combine(dry,limited.unbind(1))
        return result,sequence[...,n:].contiguous(),after


def render(peers,adapter,x,states,*,export=False):
    if not export:
        stream.check_state(peers,None,x,states[:13])
        if len(states)!=15:
            raise ValueError("Expected 13 original and two refinement states")
    _,dry,base,after = original(peers,x,states,export=export)
    y,history,context = adapter(dry,base,*states[13:],export=export)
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
