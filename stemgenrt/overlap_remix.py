"""Recover information discarded when overlapping two estimates of the same samples.

The two spectral contributions, the Drums waveform branch and the original
outputs already exist during streaming. Reuse them without future frames.
"""
import torch
from torch import nn
from torch.nn import functional as F

from . import adaptive_remix as remix
from . import specialist_exchange as link, specialist_exchange_stream as stream
from ._model.dsp import overlap_frames
from .band_export import _IRFFT1024

SCHEMA = "overlap-source-remix-v1"
SOURCES, H, RATE = link.SOURCES, link.HOP, link.RATE
ARMS = ("local","joint","collapsed")
TAPS,L = remix.TAPS,remix.L
BAND,PRIVATE,MESSAGE,HIDDEN = remix.BAND,remix.PRIVATE,remix.MESSAGE,remix.HIDDEN
CUES,CONTEXT,INPUTS = remix.CUES+12,remix.CONTEXT,8
taper,limits,frames,flatten = remix.taper,remix.limits,remix.frames,remix.flatten
route = remix.route


def specification(arm):
    if arm not in ARMS:
        raise ValueError("Unknown overlap filter")
    original = remix.specification("local" if arm=="local" else "joint")
    extra = 3*HIDDEN*(CUES-remix.CUES+2*(INPUTS-4)*L)+2*2*3*(INPUTS-4)*L*H
    state = [INPUTS*2*H,3*2*INPUTS*L]
    return original|dict(schema=SCHEMA,arm=arm,physical_cues=CUES,overlap_evidence=arm!="collapsed",
           carriers=[*original["source_order"],"waveform","drums_overlap","bass_overlap","vocals_overlap"],
           state_floats=state,additional_state_floats=sum(state),
           added_dense_macs_per_hop=original["added_dense_macs_per_hop"]+extra,overlap_scale=4.)


def signals(dry,base,collapsed=False):
    """Append the energy and two correlations of each extra waveform to the original cues."""
    features,gate = remix.signals(dry,base[:,:4])
    direct,extra = frames(base[:,:4]),frames(base[:,4:])
    if collapsed:
        extra = torch.cat((extra[:,:,:1],torch.zeros_like(extra[:,:,1:])),dim=2)
    owner = torch.cat((direct[:,:,:1],direct[:,:,:3]),dim=2)

    def power(x):
        return x.square().mean((-1,-2)).clamp_min(1.e-12)

    def correlation(x):
        return (x*extra).mean((-1,-2))/torch.sqrt(power(x)*power(extra))

    norm = power(frames(dry[:,None]))
    activity = torch.log1p(16.*extra.square().mean((-1,-2))/norm)
    return torch.cat((features,activity,correlation(owner),correlation(direct[:,:,-1:])),dim=-1),gate


def matrix_inputs(base,past):
    """Use the last original hop for the first delayed sample. No recurrence in the updates."""
    past_and_new = torch.cat((past,base),dim=-1)
    left,right = past_and_new[:,:,0],past_and_new[:,:,1]
    modes = .5*torch.stack((left+right,left-right),dim=1)
    delayed = torch.stack([modes[...,H-j:H-j+base.size(-1)] for j in TAPS],dim=3)
    return delayed.reshape(base.size(0),2,INPUTS*L,-1,H).permute(0,3,1,2,4)


def apply_filters(dry,base,history,weights,window):
    """Interpolate previous and current filters across their common input samples."""
    matrix = matrix_inputs(base,history)
    both = torch.cat((weights[:,:-1],weights[:,1:]),dim=3)
    filtered = torch.matmul(both,matrix)
    change = filtered[:,:,:,:3]*(1.-window)+filtered[:,:,:,3:]*window
    mid,side = change[:,:,0],change[:,:,1]
    moved = flatten(torch.stack((mid+side,mid-side),dim=3))
    return stream.combine(dry,(base[:,:3]+moved).unbind(1))


class OverlapRemix(nn.Module):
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
        return self.window.new_zeros(batch,INPUTS,2,H),self.window.new_zeros(batch,1,2,3,INPUTS*L)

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
        physical,gate = signals(dry,base,self.arm=="collapsed")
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
        if self.arm=="collapsed":
            filters = torch.cat((filters[...,:5,:],torch.zeros_like(filters[...,5:,:])),dim=-2)
        return filters.flatten(-2)


def inspect_adapter(model,arm):
    if (type(model) is not OverlapRemix or model.arm!=arm or model.routing!=route(arm)
            or not torch.equal(model.window.cpu(),taper()) or not torch.equal(model.scale.cpu(),limits())
            or any(t.dtype!=torch.float32 or not torch.isfinite(t).all() for t in model.parameters())):
        raise ValueError("Changed filter bank")
    return dict(**specification(arm),parameters=sum(p.numel() for p in model.parameters()))


def overlap_evidence(child,frames,previous,*,export=False):
    """Expose a bounded window-weighted difference as well as the exact incumbent signal.

    If A and B are the two predictions after separate normalization, and w
    the new frame's relative weight, the extra channel is 4w(1-w)(A-B).
    This formula uses only the joint denominator, including at the edge.
    """
    synthesis = child.synthesis
    weighted = frames*synthesis.spectral_window
    denominator = synthesis.spectral_denominator
    fraction = child.analysis_window[-2*H:-H]*synthesis.spectral_window[:H]/denominator
    if export:
        new = weighted[...,0,:H]
        signal = (new+previous)/denominator
        contrast = 4.*(new/denominator-fraction*signal)
        tail = weighted[...,0,H:]
    else:
        numerator,tail = overlap_frames(weighted,previous)
        signal = numerator/denominator.repeat(frames.size(-2))
        contrast = 4.*(weighted[...,:H]/denominator-fraction*signal.unflatten(-1,(-1,H)))
        contrast = contrast.flatten(-2)
    return signal[:,0],contrast[:,0],tail


def original(peers,x,states,*,export=False):
    bands,spectrum,wave,later = stream.analyze(peers,x,states,export=export)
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
        base,extra,tail = overlap_evidence(child,values,states[slot],export=export)
        outputs.append(base+wave if i==0 else base)
        details.append(extra)
        tails.append(tail)
    next_states = (*later[:3],tails[0],*later[4:8],tails[1],*later[9:12],tails[2])
    dry = states[0][...,-H:] if export else torch.cat((states[0][...,-H:],x),-1)[...,:x.size(-1)]
    bank = torch.cat((stream.combine(dry,outputs),torch.stack((wave,*details),dim=1)),dim=1)
    return bands,dry,bank,next_states


def mix(adapter,bands,dry,base,past,previous):
    current = adapter(bands,dry,base)
    weights = torch.cat((previous,current),dim=1)
    updated = apply_filters(dry,base,past,weights,adapter.window)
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
