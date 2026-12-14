"""Short stereo filters controlled by the streaming specialists.

Read only original samples and states. The residual path changes three
waveforms together. Other consumes exactly the opposite combined change.
No predicted sample is fed back into a specialist or the filter bank.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from . import specialist_exchange as link, specialist_exchange_stream as stream

SCHEMA = "adaptive-source-remix-v1"
SOURCES, H, RATE = link.SOURCES, link.HOP, link.RATE
ARMS = ("local","joint","open")
TAPS = (0,1,2,4,8,16,32,64,128)
L = len(TAPS)
BAND, PRIVATE, MESSAGE, HIDDEN = 16,48,24,96
CONTEXT = PRIVATE+2*MESSAGE
CUES = 24
MAXIMUM = .35
FLOOR, KNEE = 1.e-5,.005


def specification(arm):
    if arm not in ARMS:
        raise ValueError("Unexpected physical filter arm")
    projection = sum(n*BAND*(w+CONTEXT) for n,w in zip(link.BANDS,link.WIDTHS,strict=True))
    prediction = 3*HIDDEN*(CONTEXT+CUES+8*L)
    application = 2*2*3*4*L*H
    return dict(schema=SCHEMA,arm=arm,source_order=[*SOURCES,"other"],rate=RATE,hop=H,
                graph_alignment=H,flush_hops=1,algorithmic_latency_samples=256,lookahead_added_samples=0,
                band=BAND,context=CONTEXT,hidden=HIDDEN,private=PRIVATE,message=MESSAGE,physical_cues=CUES,
                taps=list(TAPS),modes=["mid","side"],maximum=MAXIMUM,gate=arm!="open",floor=FLOOR,knee=KNEE,
                peer_messages=arm!="local",state_floats=[8*H,3*8*L],additional_state_floats=8*H+3*8*L,
                added_dense_macs_per_hop=projection+prediction+application,host_qualified=False)


def route(arm):
    return link.schedule("local" if arm=="local" else "current")


def taper():
    return torch.tensor([.5-.5*math.cos(j*math.pi/(H-1)) for j in range(H)],dtype=torch.float32)


def limits():
    # Bound each learned coefficient more tightly at larger delays.
    return MAXIMUM*torch.tensor([1.,.8,.6,.5,.4,.3,.2,.15,.1],dtype=torch.float32)


def frames(samples):
    """[B,source,channel,sample] to [B,hop,source,channel,sample in hop]."""
    return samples.reshape(samples.size(0),samples.size(1),2,-1,H).permute(0,3,1,2,4)


def flatten(x):
    return x.permute(0,2,3,1,4).flatten(-2)


def signals(dry,base):
    """Physical evidence shared by all controls. Estimate activity from the emitted hop."""
    mix,original = frames(dry[:,None]),frames(base)
    def power(x):
        return x.square().mean((-1,-2))
    level = power(mix)
    energy = power(original)
    distance = power(original-mix)
    norm = level.clamp_min(1.e-12)
    activity,missing = energy/norm,distance/norm
    # Each output supplies six quantities independent of global polarity.
    corr = (original*mix).mean((-1,-2))/torch.sqrt((energy+1.e-12)*norm)
    side = .25*(original[:,:,:,0]-original[:,:,:,1]).square().mean(-1)
    edge = power(original[...,1:]-original[...,:-1])
    peak = original.abs().amax((-1,-2))
    features = torch.cat((torch.log1p(16.*activity),torch.log1p(16.*missing),corr,
                          side/(energy+1.e-12),edge/(energy+1.e-12),
                          torch.log1p(peak/torch.sqrt(norm))),dim=-1)
    def confidence(r):
        z = (r-FLOOR).clamp_min(0.)
        return (z/(KNEE+z)).square()
    # If one source already matches the dry signal, refrain from any correction.
    # Also protect quiet destinations and the residual. A mute need not be predictable.
    occupied = confidence(activity)
    shared = confidence(missing.amin(-1,keepdim=True))*occupied[...,3:4]
    gate = occupied[...,:3]*shared*(level>1.e-12).to(dry.dtype)
    return features,gate


def matrix_inputs(base,past):
    """Use the last original hop for the first delayed sample. No recurrence in the updates."""
    past_and_new = torch.cat((past,base),dim=-1)
    left,right = past_and_new[:,:,0],past_and_new[:,:,1]
    modes = .5*torch.stack((left+right,left-right),dim=1)
    delayed = torch.stack([modes[...,H-j:H-j+base.size(-1)] for j in TAPS],dim=3)
    return delayed.reshape(base.size(0),2,4*L,-1,H).permute(0,3,1,2,4)


def apply_filters(dry,base,history,weights,window):
    """Interpolate previous and current filters across their common input samples."""
    matrix = matrix_inputs(base,history)
    both = torch.cat((weights[:,:-1],weights[:,1:]),dim=3)
    filtered = torch.matmul(both,matrix)
    change = filtered[:,:,:,:3]*(1.-window)+filtered[:,:,:,3:]*window
    mid,side = change[:,:,0],change[:,:,1]
    moved = flatten(torch.stack((mid+side,mid-side),dim=3))
    return stream.combine(dry,(base[:,:3]+moved).unbind(1))


class AdaptiveRemix(nn.Module):
    """Predict a stereo filter bank from current specialist features and original audio."""
    def __init__(self,arm):
        super().__init__()
        specification(arm)
        self.arm = arm
        self.routing = route(arm)
        self.encode = nn.ModuleList(nn.Linear(w,BAND) for w in link.WIDTHS)
        self.write = nn.ModuleList(nn.Linear(BAND*n,CONTEXT) for n in link.BANDS)
        self.read = nn.ModuleList(nn.Linear(CONTEXT+CUES,HIDDEN) for _ in SOURCES)
        self.filters = nn.ModuleList(nn.Linear(HIDDEN,8*L) for _ in SOURCES)
        for layer in self.filters:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.register_buffer("window",taper())
        self.register_buffer("scale",limits())

    def initial(self,batch):
        if type(batch) is not int or batch<=0:
            raise ValueError("Expected a positive number of streams")
        return self.window.new_zeros(batch,4,2,H),self.window.new_zeros(batch,1,2,3,4*L)

    def check(self,bands,dry,base):
        if dry.ndim!=3 or dry.size(1)!=2 or min(dry.shape)<=0 or dry.size(-1)%H:
            raise ValueError("Expected complete stereo hops")
        b,t = dry.size(0),dry.size(-1)//H
        if (len(bands)!=3 or base.shape!=(b,4,2,t*H)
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
            rows.append(raw.reshape(raw.size(0),raw.size(1),2,4,L))
        filters = torch.tanh(torch.stack(rows,dim=3))*self.scale
        if self.arm!="open":
            filters = filters*gate[:,:,None,:,None,None]
        return filters.flatten(-2)


def inspect_adapter(model,arm):
    if (type(model) is not AdaptiveRemix or model.arm!=arm or model.routing!=route(arm)
            or not torch.equal(model.window.cpu(),taper()) or not torch.equal(model.scale.cpu(),limits())
            or any(t.dtype!=torch.float32 or not torch.isfinite(t).all() for t in model.parameters())):
        raise ValueError("Changed filter bank")
    return dict(**specification(arm),parameters=sum(p.numel() for p in model.parameters()))


def original(peers,x,states,*,export=False):
    bands,spectrum,wave,later = stream.analyze(peers,x,states,export=export)
    out,tails = stream.decode(peers,bands,spectrum,wave,(states[3],states[8],states[12]),export=export)
    next_states = (*later[:3],tails[0],*later[4:8],tails[1],*later[9:12],tails[2])
    dry = states[0][...,-H:] if export else torch.cat((states[0][...,-H:],x),-1)[...,:x.size(-1)]
    return bands,dry,stream.combine(dry,out),next_states


def mix(adapter,bands,dry,base,past,previous):
    current = adapter(bands,dry,base)
    weights = torch.cat((previous,current),dim=1)
    updated = apply_filters(dry,base,past,weights,adapter.window)
    return updated,base[...,-H:].contiguous(),current[:,-1:].contiguous()


def render(peers,adapter,x,states,*,export=False):
    if not export:
        stream.check_state(peers,None,x,states[:13])
        b = x.size(0)
        if (len(states)!=15 or states[13].shape!=(b,4,2,H) or states[14].shape!=(b,1,2,3,4*L)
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
