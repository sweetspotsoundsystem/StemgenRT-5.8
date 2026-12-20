"""Second-pass stereo separation for a locally readable deck, before any fader moves."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from . import window_spectrum as bank

SCHEMA = "window-source-remix-v1"
ARMS = ("local","joint","levels")
RATE, H = 44100,128
STEP, SIZE = bank.STEP,bank.SIZE
LAYERS = (32,3*32,7*32,2*32,5*32,32)
WIDTH = 32
LIMIT = .60
DELAY = 6*STEP
STATES = ("deck_samples","carrier","features","attenuation","overlap")
SHAPES = ((5,2,DELAY),(3,bank.LOW,4,2,2),(9,bank.BANDS,WIDTH),(3,3),(3,2,6*STEP))


def specification(arm):
    if arm not in ARMS:
        raise ValueError("Unknown file comparison")
    # All graphs use the same external alignment, including the trailing control.
    dense = sum(i*o for i,o in zip(LAYERS,(WIDTH,)*5+(24,),strict=True))
    projection = 4*2*3*4*bank.LOW
    params = dense+WIDTH*5+24
    state = [math.prod(t) for t in SHAPES]
    return dict(schema=SCHEMA,arm=arm,windows=SIZE,stride=STEP,bands=bank.BANDS,
                inputs=4,foregrounds=3,limit=LIMIT,phase_cues=arm!="levels",
                offsets=list(range(-6,1) if arm=="local" else range(-3,4)),
                file_playback=True,requires_completed_stems=True,live_input=False,
                lookahead_added_samples=DELAY,group_one_required_samples=DELAY+STEP+H,
                extra_context_samples=0 if arm=="local" else 3*STEP,
                alignment_samples=DELAY,parameters=params,state_floats=state,
                additional_state_floats=sum(state),added_dense_macs_per_hop=(dense*bank.BANDS+projection)//4)


def constants():
    return dict(window=torch.hann_window(SIZE,periodic=True,dtype=torch.float32),
                coordinates=bank.coordinates(),pairs=torch.tensor(bank.PAIRS,dtype=torch.long))


def inspect_adapter(model,arm):
    spec = specification(arm)
    expected = [(i,o) for i,o in zip(LAYERS,(WIDTH,)*5+(24,),strict=True)]
    if (type(model) is not WindowRemix or model.arm!=arm or len(model.layers)!=len(expected)
            or any(type(l) is not nn.Linear or (l.in_features,l.out_features)!=item or l.bias is None
                   for l,item in zip(model.layers,expected,strict=True))
            or any(not torch.equal(getattr(model,k).cpu(),v) for k,v in constants().items())
            or sum(p.numel() for p in model.parameters())!=spec["parameters"]
            or any(p.dtype!=torch.float32 or not torch.isfinite(p).all() for p in model.parameters())):
        raise ValueError("Changed complex transfer")
    return spec


def neighborhood(x,radius):
    """Slice a frequency context with zero at either edge."""
    size = x.size(2)
    pad = max(radius)
    padded = F.pad(x,(0,0,pad,pad))
    return torch.cat([padded[:,:,j+pad:j+pad+size] for j in radius],-1)


def fft(audio,export):
    if export:
        from .window_remix_export import Spectrum
        z = Spectrum.apply(audio.reshape(-1,SIZE))
        return z[:,:bank.LOW].reshape(*audio.shape[:-1],bank.LOW,2)
    z = torch.fft.rfft(audio,n=SIZE,dim=-1)
    return torch.view_as_real(z[...,:bank.LOW])


def inverse(z,export):
    if export:
        from .window_remix_export import Waveform
        v = Waveform.apply(z.reshape(-1,bank.LOW,2))
        return v.reshape(*z.shape[:-2],SIZE)
    return torch.fft.irfft(torch.view_as_complex(z.contiguous()),n=SIZE,dim=-1)


def validate(dry,stems,state):
    batch = dry.size(0)
    if (dry.ndim!=3 or batch<1 or dry.shape[1]!=2 or dry.size(-1)<STEP or dry.size(-1)%STEP
            or stems.shape!=(batch,4,2,dry.size(-1)) or len(state)!=len(SHAPES)
            or any(t.shape!=(batch,*shape) for t,shape in zip(state,SHAPES,strict=True))
            or any(t.device!=dry.device or t.dtype!=torch.float32 for t in (dry,stems,*state))):
        raise ValueError("Need aligned dry audio, four stereo estimates, and one complete deck history")


class WindowRemix(nn.Module):
    """Transfer a learned complex fraction of each estimate into the three foregrounds."""
    def __init__(self,arm):
        super().__init__()
        specification(arm)
        self.arm = arm
        for k,v in constants().items():
            self.register_buffer(k,v,persistent=False)
        self.layers = nn.ModuleList(nn.Linear(i,o) for i,o in zip(LAYERS,(WIDTH,)*5+(24,),strict=True))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def initial(self,batch):
        if type(batch) is not int or batch<=0:
            raise ValueError("Invalid batch")
        return tuple(self.window.new_zeros(batch,*s) for s in SHAPES)

    def weights(self,features,past):
        first,near,temporal,merge,wide,out = self.layers
        length = features.size(1)
        x = F.silu(first(features))
        x = x+F.silu(near(neighborhood(x,(-1,0,1))))
        history = torch.cat([past,x],1)
        center = history[:,6:6+length]
        start = 0 if self.arm=="local" else 3
        context = torch.cat([history[:,i:i+length] for i in range(start,start+7)],-1)
        joint = F.silu(temporal(context))
        dense = F.silu(merge(torch.cat([center,joint],-1)))+center
        dense = dense+F.silu(wide(neighborhood(dense,(-9,-3,0,3,9))))
        return LIMIT*torch.tanh(out(dense)),history[:,length:].contiguous()

    def render(self,dry,stems,state,*,export=False):
        if not export:
            validate(dry,stems,state)
        samples,carrier,context,prior_gate,tail = state
        b,n = dry.size(0),dry.size(-1)//STEP
        active = torch.cat((stems,dry.unsqueeze(1)),dim=1)
        full = torch.cat((samples,active),-1)
        recent = full[:,:4,:,3*STEP:]
        if export:
            frames = torch.stack([recent[...,i*STEP:i*STEP+SIZE] for i in range(n)],dim=-2)
        else:
            frames = recent.unfold(-1,SIZE,STEP)
        z = fft(frames*self.window,export).permute(0,3,4,1,2,5)
        features,gate = bank.analyze(z,self.coordinates,self.pairs,self.arm!="levels")
        w,next_context = self.weights(features,context)
        pending = torch.cat((carrier,z),dim=1)
        allowance = torch.cat((prior_gate,gate),dim=1)
        residual = bank.transfer(pending[:,:n],w,allowance[:,:n])
        correction,overlap = bank.synthesize(inverse(residual,export)*(self.window/1.5),tail)
        delayed = full[...,:n*STEP]
        drums,bass,vocals = (delayed[:,:3]+correction).unbind(1)
        other = delayed[:,4]-((drums+bass)+vocals)
        result = torch.stack((drums,bass,vocals,other),dim=1)
        return result,(full[...,n*STEP:].contiguous(),pending[:,n:].contiguous(),next_context,
                       allowance[:,n:].contiguous(),overlap)

    def forward(self,dry,stems,*state):
        return self.render(dry,stems,state or self.initial(dry.size(0)))
