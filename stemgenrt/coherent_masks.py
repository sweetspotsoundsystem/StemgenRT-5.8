"""Compare short-time stereo evidence with the existing long Bass analysis.

Phase is measured relative to a stationary sinusoid at a continuous frequency.
Only the readout uses this information. All recurrent histories, analysis and
synthesis windows, and the 128-sample input/output contract stay unchanged.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from . import mask_competition as mask, specialist_exchange as bands
from . import specialist_exchange_stream as stream
from .contextual_masks import gates, finish, FLOOR, FULL

SCHEMA = "phase-coherent-stereo-masks-v1"
ARMS = ("local","joint","magnitude")
SOURCES, H, RATE = bands.SOURCES, mask.HOP, mask.RATE
# Exact moments of the specified asymmetric short analysis window, rounded
# to float64. Tests derive them independently from the actual windows.
GAIN = .31830931550515723
DELAY = -.6244475534588946
DECAY = .06538364251205006
HANN_2 = math.pi**2/6.-1.
HANN_4 = 7.*math.pi**4/360.-math.pi**2/6.


def specification(arm):
    if arm not in ARMS:
        raise ValueError("Unknown window comparison")
    base = mask.specification("local" if arm=="local" else "joint")
    return base|dict(arm=arm,schema=SCHEMA,long_fft=4096,short_fft=1024,peak_radius=2,peak_weight_floor=.875,
            alignment="sub-bin Hann interpolation and short window moments",
            level_scale=GAIN,phase_delay=DELAY,magnitude_curvature=DECAY,
            signed_alignment=arm!="magnitude",cross_window_features=4,
            frame_guard=True,peer_activity=True,peer_codes=arm!="local",
            active_floor=FLOOR,active_full=FULL,additional_transforms=0,
            added_dense_macs_per_hop=base["added_dense_macs_per_hop"]+3*mask.BINS*mask.HIDDEN*4)


def stationary(real,imag):
    """Predict a short coefficient from nearby long coefficients.

    Both windows end at the current input hop. A sinusoid falling between
    bins accumulates phase from both the long window center and the offset
    of the short window. Retain both terms to avoid confusing detuning
    with transients. A peak at DC or Nyquist cannot use two neighbors.
    """
    amplitude = (real.square()+imag.square()).sqrt()
    # A single impulse can have identical energy in all bins. Selecting
    # one maximum gives different phases across FFT backends when they round
    # a tie differently. Interpolate all plausible peaks continuously.
    grid = torch.arange(0,2049,4,device=real.device)
    offsets = torch.arange(-2,3,device=real.device)
    bins = grid[:,None]+offsets
    valid = (bins>=0)&(bins<=2048)
    index = bins.clamp(0,2048).reshape(-1)

    def neighborhood(values):
        return values.index_select(-1,index).reshape(*real.shape[:-1],513,5)

    mid = neighborhood(amplitude)
    ref = mid.amax(-1,keepdim=True)
    # Normalized triangular weights on the upper eighth of each local range.
    weight = (mid-.875*ref).clamp_min(0.)*valid.to(real.dtype)
    weight = weight/(weight.sum(-1,keepdim=True)+1.e-12)
    lo = amplitude.index_select(-1,(index-1).clamp_min(0)).reshape_as(mid)
    hi = amplitude.index_select(-1,(index+1).clamp_max(2048)).reshape_as(mid)
    shift = (2.*(hi-lo)/(2.*mid+lo+hi+1.e-10)).clamp(-.5,.5)
    shift = shift*((bins>0)&(bins<2048)).to(real.dtype)
    offset = offsets.to(real.dtype)+shift
    angle = math.pi*shift + DELAY*offset
    sq = shift.square()
    gain = GAIN*(1.+sq*(HANN_2+HANN_4*sq))*(1.-DECAY*offset.square())
    x,y = neighborhood(real),neighborhood(imag)
    c,s = angle.cos()*gain,angle.sin()*gain
    # Average energy separately so competing phases cannot erase the
    # magnitude cue. The signed agreement remains bounded by Cauchy-Schwarz.
    power = weight*gain.square()*mid.square()
    return ((weight*(c*x-s*y)).sum(-1),(weight*(c*y+s*x)).sum(-1),power.sum(-1))


def observe(short,long,*,export=False):
    """Paired channel cues at each short bin, before choosing a comparison arm."""
    if not torch.jit.is_tracing():
        expected = torch.float32 if export else torch.complex64
        tail = (2,) if export else ()
        if (short.ndim!=4+len(tail) or short.shape[1]!=2 or short.shape[3:]!=(513,*tail)
                or long.shape!=(*short.shape[:3],2049,*tail) or short.device!=long.device
                or any(t.dtype!=expected or t.requires_grad for t in (short,long))):
            raise ValueError("Expected two aligned fixed stereo spectra")
    xr,xi = (short[...,0],short[...,1]) if export else (short.real,short.imag)
    yr,yi = (long[...,0],long[...,1]) if export else (long.real,long.imag)
    a,b,q = stationary(yr,yi)
    p = xr.square()+xi.square()
    total = p+q
    denom = total+1.e-6*total.mean(-1,keepdim=True)+1.e-9
    direction = (p-q)/denom
    signed = 2.*(xr*a+xi*b)/denom
    unsigned = 2.*(p.sqrt()*q.sqrt())/denom
    return torch.cat((direction,signed,unsigned),dim=1).permute(0,2,3,1)


class CoherentMasks(mask.Competition):
    """Learn corrections using current stereo masks, carrier and window comparison."""
    def __init__(self,arm):
        specification(arm)
        super().__init__("local" if arm=="local" else "joint")
        self.arm = arm
        self.agreement = nn.ModuleList(nn.Linear(4,mask.HIDDEN,bias=False) for _ in SOURCES)

    def forward(self,masks,cues,window,activity):
        if not torch.jit.is_tracing():
            self.check(masks,cues)
            if (window.shape!=(*cues.shape[:-1],6) or len(activity)!=3
                    or any(x.shape!=(*cues.shape[:2],1,1) for x in activity)
                    or any(x.dtype!=torch.float32 or x.device!=cues.device or x.requires_grad
                           for x in (window,*activity))):
                raise ValueError("Expected aligned window evidence and three activity gates")
        physical = (torch.cat((window[...,:2],window[...,4:]),-1)
                    if self.arm=="magnitude" else window[...,:4])
        hidden = []
        for inp,projection,identity,m in zip(self.inputs,self.agreement,self.frequency,masks,strict=True):
            z = inp(torch.cat((m,cues),dim=-1))+identity.index_select(0,self.index)
            hidden.append(F.silu(z+projection(physical)))
        result = []
        for i,z in enumerate(hidden):
            if self.arm!="local":
                z = torch.cat((z[...,:mask.OWN],hidden[(i-1)%3][...,mask.OWN:mask.OWN+mask.SHARE],
                               hidden[(i+1)%3][...,mask.OWN+mask.SHARE:]),-1)
            raw = self.update[i](F.silu(self.read[i](z)))
            delta = (mask.LIMIT*torch.tanh(raw)).reshape(*raw.shape[:-1],2,2)*mask.radius(masks[i])
            result.append(masks[i]+delta.flatten(-2)*activity[i])
        return tuple(result)


def inspect_adapter(model,arm):
    expected = sum(n.numel() for n in model.parameters())
    if (type(model) is not CoherentMasks or model.arm!=arm or arm not in ARMS or expected!=2604
            or not torch.equal(model.index.cpu(),mask.bands())
            or any(t.dtype!=torch.float32 or not torch.isfinite(t).all() for t in model.parameters())):
        raise ValueError("Invalid cross-window mask adapter")
    return dict(**specification(arm),parameters=expected)


def render(peers,adapter,x,states,*,export=False):
    if not export:
        stream.check_state(peers,adapter,x,states)
    features,spectrum,wave,after,long = stream.analyze(peers,x,states,export=export,return_long=True)
    stereo = mask.decode(peers,features)
    if adapter is not None:
        cues = mask.stereo(spectrum,export=export)
        flat = mask.vectors(stereo)
        cues_long = observe(spectrum,long,export=export)
        stereo = mask.tensors(adapter(flat,cues,cues_long,gates(flat,spectrum,export=export)))
    return finish(peers,x,states,after,stereo,spectrum,wave,export=export)


class StreamingCoherent(stream.StreamingAdapter):
    """Process thirteen original states. Share the Bass transform before decoding."""
    def __init__(self,peers,adapter):
        super().__init__(peers,adapter,inspect_adapter)

    def forward(self,x,*states):
        return render(self.peers,self.adapter,x,states or self.initial_state(x.size(0)))
