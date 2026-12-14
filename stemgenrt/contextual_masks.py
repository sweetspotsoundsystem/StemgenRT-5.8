"""Let each specialist explain its complex mask with its private recurrent features.

The three workers emit a code for each frequency and an activity estimate
for the whole frame. A worker can synthesize its own output immediately
after this exchange. No peer can modify the recurrent states of another.
"""
import torch
from torch import nn
from torch.nn import functional as F

from . import mask_competition as mask, specialist_exchange as bands
from . import specialist_exchange_stream as stream

SCHEMA = "contextual-stereo-masks-v1"
ARMS, SOURCES, H, RATE = mask.ARMS, bands.SOURCES, mask.HOP, mask.RATE
FLOOR = 2.e-4
FULL = .0125
SCALE = .5


def specification(arm):
    base = mask.specification(arm)
    extra = sum(n*w*mask.HIDDEN for n,w in zip(bands.BANDS,bands.WIDTHS,strict=True))
    return base|dict(schema=SCHEMA,band_widths=list(bands.WIDTHS),partitions=[list(a) for a in bands.EDGES],
            context_scale=SCALE,guard_identity=True,frame_guard=arm!="open",
            peer_activity=arm!="open",peer_codes=arm!="local",active_floor=FLOOR,active_full=FULL,
            added_dense_macs_per_hop=base["added_dense_macs_per_hop"]+extra)


def index(i):
    edges = bands.EDGES[i]
    return torch.tensor([j for j,(a,b) in enumerate(zip(edges,edges[1:])) for _ in range(b-a)],dtype=torch.long)


def confidence(x):
    """Smoothly enable a correction as the predicted source fraction increases."""
    u = ((x-FLOOR)/(FULL-FLOOR)).clamp(0.,1.)
    return u.square()*(3.-2.*u)


def evidence(m,weight,total):
    """Return power relative to the carrier and uncertainty about a solo or mute.

    The independent waveform branch in Drums is separate from its mask.
    These scalars estimate activity. They do not certify emitted waveforms.
    """
    real,imag = m[...,::2],m[...,1::2]
    def ratio(x):
        return ((x.square()+imag.square())*weight).sum((-2,-1),keepdim=True)/total
    level = ratio(real)
    return confidence(level),confidence(torch.minimum(level,ratio(1.-real)))


def gates(masks,spectrum,*,export=False):
    if export:
        power = spectrum[...,0].square()+spectrum[...,1].square()
    else:
        power = spectrum.real.square()+spectrum.imag.square()
    weights = power.permute(0,2,3,1)
    total = weights.sum((-2,-1),keepdim=True).clamp_min(1.e-12)
    scores = [evidence(v,weights,total) for v in masks]
    # The same three scalar activity estimates reach both the local and joint arms.
    return tuple(uncertain*torch.maximum(scores[(i+1)%3][0],scores[(i+2)%3][0])
                 for i,(_,uncertain) in enumerate(scores))


class ContextMasks(mask.Competition):
    """Fuse one recurrent context per band with the existing per-bin code."""
    def __init__(self,arm):
        super().__init__(arm)
        self.describe = nn.ModuleList(nn.Linear(w,mask.HIDDEN,bias=False) for w in bands.WIDTHS)
        self.register_buffer("bass_index",index(1))

    def encode(self,masks,cues,features):
        output = []
        for i,x in enumerate(features):
            normalized = x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1.e-6)
            description = torch.tanh(self.describe[i](normalized))*SCALE
            lookup = self.bass_index if i==1 else self.index
            z = self.inputs[i](torch.cat((masks[i],cues),dim=-1))+self.frequency[i].index_select(0,self.index)
            output.append(F.silu(z+description.index_select(-2,lookup)))
        return tuple(output)

    def forward(self,masks,cues,features,activity):
        if not torch.jit.is_tracing():
            self.check(masks,cues)
            if (len(features)!=3 or len(activity)!=3 or
                    any(x.shape!=(*cues.shape[:2],n,w) for x,n,w in zip(features,bands.BANDS,bands.WIDTHS,strict=True))
                    or any(x.shape!=(*cues.shape[:2],1,1) for x in activity)
                    or any(v.dtype!=torch.float32 or v.device!=cues.device or v.requires_grad
                           for v in (*features,*activity))):
                raise ValueError("Expected the aligned, frozen recurrent bands and three stereo frame gates")
        encoded = self.encode(masks,cues,features)
        result = []
        for i,z in enumerate(encoded):
            if self.arm!="local":
                z = torch.cat((z[...,:mask.OWN],encoded[(i-1)%3][...,mask.OWN:mask.OWN+mask.SHARE],
                               encoded[(i+1)%3][...,mask.OWN+mask.SHARE:]),-1)
            raw = self.update[i](F.silu(self.read[i](z)))
            # Every arm retains the per-bin taper. Only the open arm omits the frame gate.
            delta = (mask.LIMIT*torch.tanh(raw)).reshape(*raw.shape[:-1],2,2)*mask.radius(masks[i])
            moved = delta.flatten(-2)
            if self.arm!="open":
                moved = moved*activity[i]
            result.append(masks[i]+moved)
        return tuple(result)


def inspect_adapter(model,arm):
    expected = sum(n.numel() for n in model.parameters())
    if (type(model) is not ContextMasks or model.arm!=arm or arm not in ARMS or expected!=6764
            or not torch.equal(model.index.cpu(),index(0)) or not torch.equal(model.bass_index.cpu(),index(1))
            or any(t.dtype!=torch.float32 or not torch.isfinite(t).all() for t in model.parameters())):
        raise ValueError("Invalid recurrent context adapter")
    return dict(**specification(arm),parameters=expected)


def finish(peers,x,states,after,stereo,spectrum,wave,*,export=False):
    out,tails = stream.synthesize(peers,stereo,spectrum,wave,
                                  (states[3],states[8],states[12]),export=export)
    physical = (states[0][...,-H:] if export else torch.cat((states[0][...,-H:],x),-1)[...,:x.size(-1)])
    updated = (*after[:3],tails[0],*after[4:8],tails[1],*after[9:12],tails[2])
    return stream.combine(physical,out),updated


def render(peers,adapter,x,states,*,export=False):
    if not export:
        stream.check_state(peers,adapter,x,states)
    features,spectrum,wave,after = stream.analyze(peers,x,states,export=export)
    stereo = mask.decode(peers,features)
    if adapter is not None:
        cues = mask.stereo(spectrum,export=export)
        flat = mask.vectors(stereo)
        stereo = mask.tensors(adapter(flat,cues,features,gates(flat,spectrum,export=export)))
    return finish(peers,x,states,after,stereo,spectrum,wave,export=export)


class StreamingContext(stream.StreamingAdapter):
    """Use the original thirteen-state interface and one-hop alignment."""
    def __init__(self,peers,adapter):
        super().__init__(peers,adapter,inspect_adapter)

    def forward(self,x,*states):
        return render(self.peers,self.adapter,x,states or self.initial_state(x.size(0)))
