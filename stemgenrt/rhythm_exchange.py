"""Trainable causal transfer between the established Drums and Bass waveforms."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import bass_mask_pilot as paired, drum_conditioned_bass as cascade
from . import hopwise_solo_bass as hops, stereo_wiener as stems
from .peer_readout_training import sha

RECIPE = paired.PairedHeadRecipe("causal-rhythm-exchange-v1", ("band", "context"), ("drums_bass_exchange",))
STEPS, LR = 1536, .003
HOP, FFT, PAST, BANDS = 128, 2048, 8, 28
HISTORY = FFT - HOP
STRIDE = HOP * 64
FACTOR = 10**(.05/10)


def spectra(drums, bass, state=None):
    """Return the complex source spectra, six joint-channel features, and past state."""
    if (drums.ndim != 3 or drums.shape[1] != 2 or drums.shape != bass.shape or drums.dtype != torch.float32
            or bass.dtype != drums.dtype or bass.device != drums.device or not drums.shape[-1] or drums.shape[-1] % HOP):
        raise ValueError("Expected complete stereo float32 rhythm hops")
    waves = torch.stack((drums, bass), 1)
    batch = len(waves)
    if state is None:
        audio = waves.new_zeros(batch, 2, 2, HISTORY)
        power_history = waves.new_zeros(batch, 2, PAST, FFT//2 + 1)
    else:
        audio, power_history = state
        if (audio.shape != (batch,2,2,HISTORY) or power_history.shape != (batch,2,PAST,FFT//2+1)
                or any(v.device != waves.device or v.dtype != waves.dtype for v in state)):
            raise ValueError("Mismatched rhythm analysis state")
    joined = torch.cat((audio, waves), -1)
    window = waves.new_ones(FFT)
    angle = torch.arange(1, HISTORY+1, device=waves.device, dtype=torch.float64) * (math.pi/HISTORY)
    window[:HISTORY] = (.5-.5*angle.cos()).float()
    fields = torch.fft.rfft(joined.unfold(-1, FFT, HOP)*window)
    power = (fields.real.square()+fields.imag.square()).sum(2)
    carried = torch.cat((power_history,power),2)
    trailing = carried[:,:,:-1].unfold(2,PAST,1).mean(-1)
    d,b = power.unbind(1)
    index = torch.arange(d.shape[-1],device=waves.device)
    upper = index*2
    lower = index//2
    octave = (power[...,lower]+power[...,upper.clamp_max(FFT//2)]*(upper<=FFT//2))/(1+(upper<=FFT//2).to(power.dtype))
    def ratio(x,y):
        return torch.tanh(((x+1e-12).log()-(y+1e-12).log())*.25)
    ds,bs = fields.unbind(1)
    cross = (ds.real*bs.real+ds.imag*bs.imag).sum(1)
    coherence = (cross/(d*b).clamp_min(1e-24).sqrt()).clamp(-1,1)
    features = torch.stack((ratio(d,b),ratio(d,trailing[:,0]),ratio(b,trailing[:,1]),
                            ratio(octave[:,0],d),ratio(octave[:,1],b),coherence),-1)
    return fields,features,(joined[...,-HISTORY:].contiguous(),carried[:,:,-PAST:].contiguous())


class RhythmExchange(nn.Module):
    def __init__(self,arm):
        super().__init__()
        if arm not in RECIPE.arms:
            raise ValueError("Unknown rhythm exchange model")
        self.arm = arm
        self.offset = nn.Parameter(torch.zeros(BANDS,2))
        if arm == "context":
            self.cues = nn.Parameter(torch.zeros(BANDS,6,2))
        hz = torch.arange(FFT//2+1,dtype=torch.float64)*(44100/FFT)
        self.register_buffer("bands",(3*torch.log2(1+hz/32)).long().clamp_max(BANDS-1))
        self.provenance = {}

    def forward(self,fields,features):
        gains = self.offset[self.bands]
        if self.arm == "context":
            gains = gains + torch.einsum("btfk,fks->btfs",features,self.cues[self.bands])
        gain_d,gain_b = (.5*torch.tanh(gains)).unbind(-1)
        ds,bs = fields.unbind(1)
        # A real gain shared over both stereo channels retains each source's phase.
        if self.arm == "context":
            gain_d,gain_b = gain_d.unsqueeze(1),gain_b.unsqueeze(1)
        delta = ds*gain_d+bs*gain_b
        return torch.fft.irfft(delta,n=FFT)[...,-HOP:].flatten(-2)

    def specification(self):
        return dict(schema=RECIPE.schema,arm=self.arm,trainable_parameters=sum(w.numel() for w in self.parameters()),
                    fft=FFT,hop=HOP,past_hops=PAST,energy_bound_db=.05,training=self.provenance)


def parameters(model):
    return dict(model.named_parameters())


def deploy(path,digest,arm,peers):
    if arm not in RECIPE.arms or sha(path)!=digest:
        raise ValueError("Changed rhythm exchange checkpoint or model")
    payload = paired.validated_payload(torch.load(path,map_location="cpu",weights_only=True),recipe=RECIPE,learning_rate=LR)
    if (payload["step"]!=STEPS or payload["steps"]!=STEPS or payload["parents"]!=peers or len(payload["rng"]["cuda"])!=1
            or any(row["training_device"]!="cuda:0" for row in payload["history"])):
        raise ValueError("Expected both completed CUDA rhythm fits and their registered parents")
    model = RhythmExchange(arm).eval().requires_grad_(False)
    paired.apply_heads(model,payload["arms"][arm]["parameters"],parameters=parameters)
    model.provenance = dict(plan_sha256=payload["plan_sha256"],checkpoint_sha256=digest,updates=STEPS,parents=peers)
    return model


def load_head(plan,plan_sha,path,digest,arm,device):
    if (plan["schema"]!=RECIPE.schema or plan["fit_device"]!="cuda" or plan["steps"]!=STEPS
            or not {"drums","bass","vocals"}==set(plan["peers"])):
        raise ValueError("Mismatched rhythm training plan")
    model = deploy(path,digest,arm,plan["peers"])
    if model.provenance["plan_sha256"]!=plan_sha:
        raise ValueError("Rhythm weights are bound to a different training plan")
    return model.to(device)


def transfer(mix,drums,bass,delta):
    """Apply one common safe displacement on each stereo hop, including partial tails."""
    if (mix.shape!=drums.shape or bass.shape!=mix.shape or delta.shape!=mix.shape or mix.shape[1]!=2
            or any(v.device!=mix.device or v.dtype!=torch.float32 for v in (drums,bass,delta,mix))):
        raise ValueError("Mismatched physical exchange inputs")
    m,d,b,x = (hops._hops(v).double() for v in (mix,drums,bass,delta))
    inner = lambda left,right:(left*right).sum((1,3),keepdim=True)
    # The feasible portion of the ray begins at the original estimate, which is inside every ball.
    with torch.no_grad():
        a = inner(x,x)
        def limit(base,direction):
            dot = inner(base,direction)
            slack = (FACTOR-1)*inner(base,base)
            root = (dot.square()+a*slack).clamp_min(0).sqrt()
            forward = torch.where(dot>=0,slack/(root+dot).clamp_min(1e-300),
                                  (root-dot)/a.clamp_min(1e-300))
            return torch.where(a>0,forward,1.).clamp(0,1)
        scale = torch.stack((limit(d,-x),limit(d-m,-x),limit(b,x),limit(b-m,x))).amin(0)
        scale = torch.where(scale<1,scale*(1-2.**-16),scale)
        def safe(left,right):
            return ((inner(left,left)<=FACTOR*inner(d,d))&(inner(left-m,left-m)<=FACTOR*inner(d-m,d-m))
                    &(inner(right,right)<=FACTOR*inner(b,b))&(inner(right-m,right-m)<=FACTOR*inner(b-m,b-m)))
        def valid(t):
            return safe((d-t*x).float().double(),(b+t*x).float().double())
        shorter = scale*(1-2.**-10)
        scale = torch.where(valid(scale),scale,torch.where(valid(shorter),shorter,0.))
    count = mix.shape[-1]
    return tuple(y.float().flatten(-2)[...,:count] for y in (d-scale*x,b+scale*x))


def windows(drums,bass,device):
    state=None
    for left in range(0,drums.shape[-1],STRIDE):
        d,b=(t[...,left:left+STRIDE].to(device) for t in (drums,bass))
        pad=(-d.shape[-1])%HOP
        field,features,state=spectra(F.pad(d,(0,pad)),F.pad(b,(0,pad)),state)
        yield left,d,b,field,features


def base_sources(peers,mix,device,bass_gain):
    first,drums,vocals,directions=cascade.outputs(peers,mix,device)
    return first,drums,first+bass_gain*directions["second_pass"],vocals


@torch.inference_mode()
def render(peers,mix,device,bass_gain,head):
    _,drums,bass,vocal=base_sources(peers,mix,device,bass_gain)
    out=torch.empty(len(mix),4,2,mix.shape[-1],dtype=torch.float32)
    for at,d,b,field,cues in windows(drums,bass,device):
        sl=slice(at,at+d.shape[-1])
        m,v=mix[...,sl].to(device),vocal[...,sl].to(device)
        left,right=transfer(m,d,b,head(field,cues)[...,:d.shape[-1]])
        triple=torch.stack((left,right,v),1)
        stems.certify(m,torch.stack((d,b,v),1),triple)
        out[...,sl]=stems.complete(m,triple).cpu()
    return out


class RhythmExchangeSession:
    def __init__(self,session,info,head):
        if (info.get("arm")!="second_pass" or info.get("graph_alignment_samples")!=256 or info.get("sample_rate")!=44100
                or info.get("hop_samples")!=HOP or next(head.parameters()).device.type!="cpu"):
            raise ValueError("Mismatched rhythm exchange graph, weights or alignment")
        self.graph,self.interface,self.head=session,info["interface"],head
        self.reset()

    def reset(self):
        self.states=[np.zeros(s,np.float32) for s in self.interface["input_shapes"][2:]]
        self.pending=[None,None]
        self.analysis=None

    @torch.inference_mode()
    def step(self,chunk,valid):
        if chunk.shape!=(1,2,HOP) or chunk.dtype!=np.float32 or not isinstance(valid,(int,np.integer)) or not 0<=valid<=HOP:
            raise ValueError("Expected a stereo float32 hop and physical sample count")
        wave=chunk.copy();wave[...,valid:]=0
        feeds=[wave,np.array([valid],np.float32),*self.states]
        complete,*self.states=self.graph.run(None,dict(zip(self.interface["input_names"],feeds,strict=True)))
        out=np.zeros((1,4,2,HOP),np.float32)
        previous=self.pending[0]
        if previous is not None:
            delayed,n=previous
            current=torch.from_numpy(complete.copy())
            current[...,n:]=0
            d,b,v=current[:,:3].unbind(1)
            fields,cues,self.analysis=spectra(d,b,self.analysis)
            if n:
                mix=torch.from_numpy(delayed[...,:n])
                left,right=transfer(mix,d[...,:n],b[...,:n],self.head(fields,cues)[...,:n])
                out[...,:n]=stems.complete(mix,torch.stack((left,right,v[...,:n]),1)).numpy()
        self.pending=[self.pending[1],(wave,valid)]
        return out
