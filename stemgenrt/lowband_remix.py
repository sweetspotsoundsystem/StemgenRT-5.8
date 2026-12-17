"""Study fine bass structure while retaining one 128-sample live call."""
import math

import torch
from torch import nn

from . import lowband_spectrum as bank, hop_remix as short
from . import preview_remix as source, specialist_exchange_stream as stream

SCHEMA = "lowband-source-remix-v1"
ARMS = ("local","joint","shallow")
SOURCES,H,RATE = source.SOURCES,source.H,source.RATE
SIZE,BANDS,HISTORY,WIDTH = bank.SIZE,bank.BANDS,short.HISTORY,short.WIDTH
SHAPES = ((4,2,2*H+bank.CARRY),(HISTORY,BANDS,WIDTH))
LAYERS,LIMIT = short.LAYERS,short.LIMIT
frames,flatten,original = source.frames,source.flatten,source.original


def specification(arm):
    if arm not in ARMS:
        raise ValueError("Unknown bass resolution")
    state = [math.prod(s) for s in SHAPES]
    dense = sum(i*o for i,o in LAYERS)
    transfer = 4*2*3*4*bank.LOW
    project = (8*2+6)*H*bank.K*2
    phase = (bank.PAST+2)*8*bank.K*4
    return short.specification("local" if arm=="local" else "joint")|dict(
                schema=SCHEMA,bands=BANDS,arm=arm,
                previous_samples=(2 if arm=="shallow" else bank.PAST)*H,
                low_fft_size=bank.POINTS,low_fft_bins=bank.K,prior_steps=bank.PAST,
                state_floats=state,additional_state_floats=sum(state),
                added_dense_macs_per_hop=dense*BANDS+transfer+project+phase,
                partial_dft_macs=project+phase,power_evidence=[short.ceiling.LOW,short.ceiling.HIGH],
                inline_alignment_samples=127,inline_delay_samples=255,
                inline_function="emit_inline",extra_queue_samples=0)


def constants(arm):
    spec = short.constants()
    spec.update(bank.constants(arm=="shallow"),**bank.order(),coordinates=bank.coordinates())
    return spec


def inspect_adapter(model,arm):
    config = specification(arm)
    if (type(model) is not LowbandRemix or model.arm!=arm or len(model.layers)!=len(LAYERS)
            or any(type(m) is not nn.Linear or (m.in_features,m.out_features)!=shape
                   for m,shape in zip(model.layers,LAYERS,strict=True))
            or any(t.dtype!=torch.float32 or not torch.isfinite(t).all() for t in model.parameters())
            or sum(p.numel() for p in model.parameters())!=config["parameters"]
            or any(getattr(model,k).dtype!=v.dtype or not torch.equal(getattr(model,k).cpu(),v)
                   for k,v in constants(arm).items())):
        raise ValueError("Changed bass resolution")
    return config


def protect(dry,old,proposal,weight,arm):
    """Require evidence of each source in this call before raising its power limit."""
    p,x = frames(old).contiguous(),frames(dry[:,None]).contiguous()
    q = frames(proposal).contiguous()
    before = short.balls.energies(p,x)
    if arm=="local":
        extra = torch.zeros_like(before[...,0])
    else:
        extra = short.ceiling.allowance(x,before,"joint")
    z = short.ceiling.project(x,p,q,weight,extra[...,None,None])
    y = p+weight*(z-p)
    after = short.balls.energies(y,x)
    ok = ((after[...,0]<=(1.+short.balls.ROUND)*(1.+extra)*before[...,0])
          & (after[...,1]<=(1.+short.balls.ROUND)*before[...,1]))
    return flatten(torch.where(ok[...,None,None],y,p))


def validate(dry,base,past,context,device):
    if (dry.ndim!=3 or dry.size(1)!=2 or min(dry.shape)<1 or dry.size(-1)%H
            or base.shape!=(dry.size(0),8,2,dry.size(-1))
            or past.shape!=(dry.size(0),*SHAPES[0]) or context.shape!=(dry.size(0),*SHAPES[1])
            or any(t.dtype!=torch.float32 or t.device!=device for t in (dry,base,past,context))):
        raise ValueError("Expected complete hops and the two low-frequency state tensors")


class LowbandRemix(nn.Module):
    """Use short estimates throughout and compressed older estimates only below 690 Hz."""
    def __init__(self,arm):
        super().__init__()
        specification(arm)
        self.arm = arm
        for name,value in constants(arm).items():
            self.register_buffer(name,value,persistent=False)
        self.layers = nn.ModuleList(nn.Linear(i,o) for i,o in LAYERS)
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def initial(self,batch):
        if type(batch) is not int or batch<=0:
            raise ValueError("Expected a positive stream count")
        return tuple(self.window.new_zeros(batch,*s) for s in SHAPES)

    def weights(self,features,past):
        # Each resolution gets its own coefficient. Neighboring bands
        # exchange evidence after a stable sort by physical frequency.
        ordered = features.index_select(2,self.order)
        w,history = short.HopRemix.weights(self,ordered,past)
        return w.index_select(2,self.slot),history

    def previous(self,history):
        if history.shape[1:]!=(4,2,bank.PAST*H):
            raise ValueError("Expected fourteen prior hops")
        coefficients = bank.compress(frames(history).permute(0,2,3,1,4),self.partial)
        return torch.cat((history[...,-2*H:],coefficients.flatten(3)),dim=-1)

    def forward(self,dry,base,past,context,*,export=False):
        if not export:
            validate(dry,base,past,context,self.window.device)
        current = base[:,:4]
        sequence = torch.cat((past[...,:2*H],current),-1)
        n = dry.size(-1)
        before = [frames(sequence[...,i*H:i*H+n]) for i in range(2)]
        present = frames(current)
        pending = source.cap_preview(present,frames(base[:,4:]))
        audio = torch.cat((*before,present,pending),dim=-1)*self.window
        wide = short.fft(audio,export).permute(0,1,4,2,3,5)
        low,trust,new = bank.spectrum(
            present.permute(0,2,3,1,4),pending.permute(0,2,3,1,4),past[...,2*H:],
            self.partial,self.fade,self.rotation,self.arm=="shallow")
        joined = torch.cat((wide,low*bank.SCALE),dim=2)
        features,gate = bank.analyze(joined,self.coordinates,self.pairs)
        weights,after = self.weights(features,context)
        z = bank.transfer(joined,weights,gate)
        a = short.inverse(z[...,:bank.SHORT,:],export)[...,2*H:3*H]
        b = bank.reconstruct(z[...,bank.SHORT:,:],self.waveform)/bank.SCALE
        delta = a+trust[:,:,:3,None,None]*b
        primary = current[:,:3]
        limited = protect(dry,primary,primary+flatten(delta),self.edges,self.arm)
        result = stream.combine(dry,limited.unbind(1))
        return result,torch.cat((sequence[...,n:],new),dim=-1).contiguous(),after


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
    additional_states = ("bass_history","previous_features")

    def __init__(self,peers,adapter):
        super().__init__(peers,adapter,inspect_adapter)

    def initial_state(self,batch):
        return (*stream.begin(self.peers,batch),*self.adapter.initial(batch))

    def forward(self,x,*states):
        return render(self.peers,self.adapter,x,states or self.initial_state(x.size(0)))
