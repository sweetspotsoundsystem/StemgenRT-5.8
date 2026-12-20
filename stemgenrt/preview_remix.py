"""Read positive offsets from the audio already inside the streaming call.

For each emitted hop the separator has just consumed the next 128 dry
samples. Its three spectral decoders also supply unfinished contributions
for that time. Use these as causal preview signals without advancing state.
"""
import torch
from torch import nn
from torch.nn import functional as F

from . import adaptive_remix as remix
from .hop_spectrum import _amplitude
from . import specialist_exchange as link, specialist_exchange_stream as stream
from ._model.dsp import overlap_frames
from .band_export import _IRFFT1024

SCHEMA = "preview-source-remix-v1"
SOURCES, H, RATE = link.SOURCES, link.HOP, link.RATE
ARMS = ("local","joint","trailing")
TAPS,L = remix.TAPS,remix.L
BAND,PRIVATE,MESSAGE,HIDDEN = remix.BAND,remix.PRIVATE,remix.MESSAGE,remix.HIDDEN
CUES,CONTEXT,INPUTS = remix.CUES+12,remix.CONTEXT,8
taper,limits,frames,flatten = remix.taper,remix.limits,remix.frames,remix.flatten
route = remix.route
AHEAD = (1,2,3,4,6,8,16,32,64)
BACK = (3,5,6,7,10,12,24,48,96)
MAX_PREVIEW = 1.


def specification(arm):
    if arm not in ARMS:
        raise ValueError("Unknown preview filter")
    original = remix.specification("local" if arm=="local" else "joint")
    extra = 3*HIDDEN*(CUES-remix.CUES+2*(INPUTS-4)*L)+2*2*3*(INPUTS-4)*L*H
    state = [4*2*H,3*2*INPUTS*L]
    extra_offsets = [-k for k in BACK] if arm=="trailing" else list(AHEAD)
    return original|dict(schema=SCHEMA,arm=arm,physical_cues=CUES,
           extra_sample_offsets=extra_offsets,preview_limit=MAX_PREVIEW,
           preview_channels=[*SOURCES,"remainder"],preview_waveform_branch=False,
           state_floats=state,additional_state_floats=sum(state),
           added_dense_macs_per_hop=original["added_dense_macs_per_hop"]+extra)


def signals(dry,base):
    """Include preview energy and cross-hop correlations in all three arms."""
    features,gate = remix.signals(dry,base[:,:4])
    direct,extra = frames(base[:,:4]),frames(base[:,4:])

    def power(x):
        return x.square().mean((-1,-2)).clamp_min(1.e-12)

    def correlation(x):
        return (x*extra).mean((-1,-2))/torch.sqrt(power(x)*power(extra))

    norm = power(frames(dry[:,None]))
    activity = torch.log1p(16.*extra.square().mean((-1,-2))/norm)
    return torch.cat((features,activity,correlation(direct),correlation(direct[:,:,-1:])),dim=-1),gate


def cap_preview(current,provisional):
    """Limit each hop jointly. This does not bound individual peaks."""
    reference = current.square().sum((-1,-2,-3),keepdim=True)
    energy = provisional.square().sum((-1,-2,-3),keepdim=True)
    ratio = _amplitude(reference/energy.clamp_min(1.e-12))
    return provisional*ratio.clamp_max(MAX_PREVIEW)


def modes(x):
    left,right = x[:,:,:,0],x[:,:,:,1]
    return .5*torch.stack((left+right,left-right),dim=2)


def matrix_inputs(base,past,trailing=False):
    """Only the current call's tail supplies samples after the emitted hop."""
    direct = base[:,:4]
    causal = remix.matrix_inputs(direct,past)
    current = frames(direct)
    if trailing:
        previous = frames(torch.cat((past,direct),dim=-1)[...,:direct.size(-1)])
        block = modes(torch.cat((previous,current),dim=-1))
        offsets = [H-j for j in BACK]
    else:
        preview = cap_preview(current,frames(base[:,4:]))
        block = modes(torch.cat((current,preview),dim=-1))
        offsets = AHEAD
    new = torch.stack([block[...,k:k+H] for k in offsets],dim=4)
    return torch.cat((causal,new.flatten(3,4)),dim=3)


def apply_filters(dry,base,history,weights,window,trailing=False):
    """Interpolate previous and current filters across their common input samples."""
    matrix = matrix_inputs(base,history,trailing)
    both = torch.cat((weights[:,:-1],weights[:,1:]),dim=3)
    filtered = torch.matmul(both,matrix)
    change = filtered[:,:,:,:3]*(1.-window)+filtered[:,:,:,3:]*window
    mid,side = change[:,:,0],change[:,:,1]
    moved = flatten(torch.stack((mid+side,mid-side),dim=3))
    return stream.combine(dry,(base[:,:3]+moved).unbind(1))


class PreviewRemix(nn.Module):
    """Predict a stereo filter bank from current specialist features and original audio."""
    def __init__(self,arm):
        super().__init__()
        specification(arm)
        self.arm = arm
        self.routing = route(arm)
        self.encode = nn.ModuleList(nn.Linear(w,BAND) for w in link.WIDTHS)
        self.write = nn.ModuleList(nn.Linear(BAND*n,CONTEXT) for n in link.BANDS)
        self.read = nn.ModuleList(nn.Linear(CONTEXT+CUES,HIDDEN) for _ in SOURCES)
        self.filters = nn.ModuleList(nn.Linear(HIDDEN,2*INPUTS*L) for _ in SOURCES)
        for layer in self.filters:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.register_buffer("window",taper())
        self.register_buffer("scale",limits())

    def initial(self,batch):
        if type(batch) is not int or batch<=0:
            raise ValueError("Expected a positive number of streams")
        return self.window.new_zeros(batch,4,2,H),self.window.new_zeros(batch,1,2,3,INPUTS*L)

    def check(self,bands,dry,base):
        if dry.ndim!=3 or dry.size(1)!=2 or min(dry.shape)<=0 or dry.size(-1)%H:
            raise ValueError("Expected complete stereo hops")
        b,t = dry.size(0),dry.size(-1)//H
        if (len(bands)!=3 or base.shape!=(b,INPUTS,2,t*H)
                or any(x.shape!=(b,t,n,w) for x,n,w in zip(bands,link.BANDS,link.WIDTHS,strict=True))
                or any(x.dtype!=torch.float32 or x.device!=self.window.device or x.requires_grad
                       for x in (*bands,dry,base))):
            raise ValueError("Expected fixed specialist features and outputs")

    def forward(self,bands,dry,base):
        if not torch.jit.is_tracing():
            self.check(bands,dry,base)
        physical,gate = signals(dry,base)
        messages = []
        for x,layer,write in zip(bands,self.encode,self.write,strict=True):
            normal = x/torch.sqrt(x.square().mean(-1,keepdim=True)+1.e-6)
            messages.append(F.silu(write(F.silu(layer(normal)).flatten(-2))))
        rows = []
        for i,left,right in self.routing:
            hidden = torch.cat((messages[i][...,:PRIVATE],messages[left][...,PRIVATE:PRIVATE+MESSAGE],
                                messages[right][...,PRIVATE+MESSAGE:],physical),dim=-1)
            raw = self.filters[i](F.silu(self.read[i](hidden)))
            rows.append(raw.reshape(raw.size(0),raw.size(1),2,INPUTS,L))
        filters = torch.tanh(torch.stack(rows,dim=3))*self.scale
        filters = filters*gate[:,:,None,:,None,None]
        return filters.flatten(-2)


def inspect_adapter(model,arm):
    if (type(model) is not PreviewRemix or model.arm!=arm or model.routing!=route(arm)
            or not torch.equal(model.window.cpu(),taper()) or not torch.equal(model.scale.cpu(),limits())
            or any(t.dtype!=torch.float32 or not torch.isfinite(t).all() for t in model.parameters())):
        raise ValueError("Changed filter bank")
    return dict(**specification(arm),parameters=sum(p.numel() for p in model.parameters()))


def sample_halves(child,frames,previous,*,export=False):
    """Keep the original overlap-add. The tail is provisional until the next call.

    Normalize the pending contribution by the fixed two-frame denominator.
    Its single window can vanish. No inverse of that window is needed.
    """
    synthesis = child.synthesis
    weighted = frames*synthesis.spectral_window
    denominator = synthesis.spectral_denominator
    if export:
        tail = weighted[...,0,H:]
        signal = (weighted[...,0,:H]+previous)/denominator
        ahead = tail/denominator
    else:
        numerator,tail = overlap_frames(weighted,previous)
        signal = numerator/denominator.repeat(frames.size(-2))
        ahead = (weighted[...,H:]/denominator).flatten(-2)
    return signal[:,0],ahead[:,0],tail


def original(peers,x,states,*,export=False,return_memory=False,return_local=False,exchange=None):
    bands,spectrum,wave,later,*memory = stream.analyze(
        peers,x,states,export=export,return_memory=return_memory,return_local=return_local,exchange=exchange)
    outputs,details,tails = [],[],[]
    for i,(key,slot) in enumerate(zip(SOURCES,(3,8,12),strict=True)):
        child = peers[key]
        mask = child.backbone.decode_masks(bands[i])
        z = stream.coefficients(mask,spectrum,export=export)
        if export:
            raw = _IRFFT1024.apply(z.reshape(2,513,2))
            values = raw[...,768:].reshape(1,1,2,1,2*H)
        else:
            values = torch.fft.irfft(z,n=1024,dim=-1)[...,768:]
        base,extra,tail = sample_halves(child,values,states[slot],export=export)
        outputs.append(base+wave if i==0 else base)
        details.append(extra)
        tails.append(tail)
    next_states = (*later[:3],tails[0],*later[4:8],tails[1],*later[9:12],tails[2])
    dry = states[0][...,-H:] if export else torch.cat((states[0][...,-H:],x),-1)[...,:x.size(-1)]
    bank = torch.cat((stream.combine(dry,outputs),stream.combine(x,details)),dim=1)
    return bands,dry,bank,next_states,*memory


def mix(adapter,bands,dry,base,past,previous):
    current = adapter(bands,dry,base)
    weights = torch.cat((previous,current),dim=1)
    updated = apply_filters(dry,base,past,weights,adapter.window,adapter.arm=="trailing")
    return updated,base[:,:4,:,-H:].contiguous(),current[:,-1:].contiguous()


def render(peers,adapter,x,states,*,export=False):
    if not export:
        stream.check_state(peers,None,x,states[:13])
        b = x.size(0)
        if (len(states)!=15 or states[13].shape!=(b,4,2,H) or states[14].shape!=(b,1,2,3,INPUTS*L)
                or any(q.device!=x.device or q.dtype!=x.dtype for q in states[13:])):
            raise ValueError("Missing original samples or previous filter coefficients")
    bands,dry,base,after = original(peers,x,states,export=export)
    result,last,filters = mix(adapter,bands,dry,base,*states[13:])
    return result,(*after,last,filters)


class StreamingRemix(stream.StreamingAdapter):
    additional_states = ("prior_sources","prior_filters")

    def __init__(self,peers,adapter):
        super().__init__(peers,adapter,inspect_adapter)

    def initial_state(self,batch):
        return (*stream.begin(self.peers,batch),*self.adapter.initial(batch))

    def forward(self,x,*states):
        return render(self.peers,self.adapter,x,states or self.initial_state(x.size(0)))
