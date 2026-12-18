"""One pass through three independent recurrent stacks and their existing decoders.

The front end ends at the inputs to mask_hidden. Only the mask features
change. The recurrent layers retain separate states, the Drums waveform
path is untouched and the physical mixture is delayed by one hop.
"""
import torch
from torch import nn
from torch.nn import functional as F

from . import specialist_exchange as link
from ._model.dsp import require
from .band_export import _IRFFT1024, _RFFT4096, carrier_features
from ._export.fp32 import _RFFT1024

D, B, V = link.SOURCES
H = link.HOP


def verify(peers):
    require(tuple(peers)==link.SOURCES, "Wrong source order")
    for i,(name,m) in enumerate(peers.items()):
        require(tuple(m.sources)==(name,) and m.backbone.width==link.WIDTHS[i]
                and tuple(m.backbone.edges)==link.EDGES[i] and m.history_samples==(3968 if i==1 else 896)
                and getattr(m,"waveform_basis",0)==(256 if i==0 else 0)
                and m.architecture_metadata["hop_samples"]==m.architecture_metadata["graph_alignment_samples"]==H and m.architecture_metadata["flush_hops"]==1
                and not any(module.training for module in m.modules())
                and not any(x.requires_grad for x in m.parameters()),
                "Expected the unchanged three streaming specialists")
        require(torch.equal(m.analysis_window,peers[D].analysis_window)
                and torch.equal(m.synthesis.spectral_window,peers[D].synthesis.spectral_window)
                and torch.equal(m.synthesis.spectral_denominator,peers[D].synthesis.spectral_denominator),
                "The carrier and synthesis normalizations must be identical")


def encode_input(model,features,long):
    core = model.backbone
    z = core.encode_features(features)
    if long is not None:
        added = []
        for module,(i,j,w) in zip(core.long_encoders,core.long_groups,strict=True):
            chunk = long[...,core.long_edges[i]:core.long_edges[j]]
            chunk = chunk.reshape(*features.shape[:2],2,j-i,w)
            added.append(module(chunk.permute(0,1,3,2,4).flatten(3)))
        z = z + torch.cat(added,dim=2)
    return z


def encode(model,features,long,local,glob,*,return_memory=False,return_local=False):
    z = encode_input(model,features,long)
    return model.backbone.temporal_context(z,local,glob,return_memory=return_memory,return_local=return_local)


def analyze(peers, audio, states, *, export=False, return_long=False, return_memory=False, return_local=False, exchange=None):
    """Compute one carrier, the long Bass evidence, and the three private pre-mask tensors."""
    # State indices are 0..4 Drums, 5..8 Bass, 9..12 Vocals.
    short = torch.cat((states[0],audio),-1)
    long = torch.cat((states[5],audio),-1)
    voice = torch.cat((states[9],audio),-1)
    if export:
        spectrum = _RFFT1024.apply((short*peers[D].analysis_window).reshape(2,1024)).reshape(1,2,1,513,2)
        features = carrier_features(spectrum)
        wide = _RFFT4096.apply((long*peers[B].long_analysis_window).reshape(2,4096)).reshape(1,2,1,2049,2)
        power = wide[...,0].square()+wide[...,1].square()
    else:
        spectrum = torch.fft.rfft(short.unfold(-1,1024,H)*peers[D].analysis_window)
        power = spectrum.real.square()+spectrum.imag.square()
        scale = power.mean((1,3),keepdim=True).clamp_min(1.e-8).sqrt()
        normalized = spectrum/scale
        features = torch.stack((normalized.real,normalized.imag,
                                torch.log1p((power+1.e-12).sqrt()/scale)),-1).permute(0,2,1,3,4)
        wide = torch.fft.rfft(long.unfold(-1,4096,H)*peers[B].long_analysis_window)
        power = wide.real.square()+wide.imag.square()
    scale = power.mean((1,3),keepdim=True).clamp_min(1.e-8).sqrt()
    low = torch.log1p((power+1.e-12).sqrt()/scale).permute(0,2,1,3)
    if exchange is None:
        drums,dl,dg,context,*dm = encode(peers[D],features,None,states[1],states[2],return_memory=return_memory,return_local=return_local)
        bass,bl,bg,_,*bm = encode(peers[B],features,low,states[6],states[7],return_memory=return_memory,return_local=return_local)
        vocals,vl,vg,_,*vm = encode(peers[V],features,None,states[10],states[11],return_memory=return_memory,return_local=return_local)
    else:
        (drums,dl,dg,context,*dm),(bass,bl,bg,_,*bm),(vocals,vl,vg,_,*vm) = exchange(
            peers,features,low,states,export=export,return_memory=return_memory,return_local=return_local)
    branch = peers[D]
    if export:
        wave_input = short[...,-256:].reshape(1,1,512)
    else:
        frames = short.unfold(-1,1024,H)
        wave_input = frames[...,-256:].permute(0,2,1,3).flatten(2)
    basis = torch.tanh(branch.waveform_encode(wave_input))
    gates = torch.sigmoid(branch.waveform_gates(context))
    raw = branch.waveform_decode(basis*gates).reshape(audio.size(0),-1,2,256).permute(0,2,1,3)
    if export:
        window = raw[:,None]*branch.synthesis.window
        emitted = window[...,0,:H]+states[4]
        next_tail = window[...,0,H:]
    else:
        emitted,next_tail = branch.synthesis.waveform(raw[:,None],states[4])
    later = (short[...,-896:].clone(),dl,dg,states[3],next_tail,
             long[...,-3968:].clone(),bl,bg,states[8],voice[...,-896:].clone(),vl,vg,states[12])
    result = (drums,bass,vocals),spectrum,emitted[:,0],later
    # The readout may inspect the existing Bass transform without another FFT.
    if return_long:
        result = (*result,wide)
    # These are the existing last-layer GRU outputs, one per worker and hop.
    if return_local:
        return (*result,(dm[0],bm[0],vm[0]),(dm[1],bm[1],vm[1]))
    return (*result,(dm[0],bm[0],vm[0])) if return_memory else result


def affine(module, x):
    """Use the non-expanded batched gradient path for fixed readout matrices."""
    values = x.movedim(-2,0).flatten(1,-2)
    y = torch.bmm(values,module.weight.transpose(-2,-1))
    y = y.reshape(module.weight.size(0),*x.shape[:-2],module.out_features).movedim(0,-2)
    return y if module.bias is None else y+module.bias


def mask_train(core,x):
    hidden = F.silu(affine(core.mask_hidden,x))
    masks = []
    for module,(i,j,w) in zip(core.mask_heads,core.groups,strict=True):
        y = affine(module,hidden[:,:,i:j]).reshape(*x.shape[:2],j-i,1,2,w,2)
        masks.append(y.permute(0,1,3,4,2,5,6).flatten(4,5))
    return torch.cat(masks,4)


def decode(peers, bands, spectrum, waveform, tails, *, export=False, batched_grad=False):
    """Apply the original frozen mask maps and overlap once per specialist."""
    masks = tuple(mask_train(peers[k].backbone,x) if batched_grad else peers[k].backbone.decode_masks(x)
                  for k,x in zip(link.SOURCES,bands,strict=True))
    return synthesize(peers,masks,spectrum,waveform,tails,export=export)


def masked_carrier(masks,spectrum,*,export=False):
    """One diagonal complex multiplication on both channels."""
    if export:
        masks = masks.permute(0,2,3,1,4,5)
        a,b = spectrum[:,None,...,0],spectrum[:,None,...,1]
        return torch.stack((a*masks[...,0]-b*masks[...,1],
                            a*masks[...,1]+b*masks[...,0]),-1)
    coeff = torch.view_as_complex(masks.contiguous()).permute(0,2,3,1,4)
    return spectrum[:,None]*coeff


def coefficients(masks,spectrum,*,export=False):
    """A tuple adds the off-diagonal pair before the single inverse transform."""
    if isinstance(masks,tuple):
        direct,other = masks
        return (masked_carrier(direct,spectrum,export=export)
                +masked_carrier(other,spectrum.flip(1),export=export))
    return masked_carrier(masks,spectrum,export=export)


def synthesis_frame(child,masks,spectrum,previous,*,export=False):
    """Spectral synthesis for one independently stateful source."""
    separated = coefficients(masks,spectrum,export=export)
    if export:
        frames = _IRFFT1024.apply(separated.reshape(2,513,2))
        f = frames[...,768:].reshape(1,1,2,256)*child.synthesis.spectral_window
        emitted = (f[...,:H]+previous)/child.synthesis.spectral_denominator
        tail = f[...,H:]
    else:
        emitted,tail = child.synthesis.spectral(separated,previous)
    return emitted[:,0],tail


def synthesize(peers, decoded, spectrum, waveform, tails, *, export=False):
    """Apply three aligned complex masks to the same carrier without changing the waveform branch."""
    outputs,new = [],[]
    for source,masks,previous in zip(link.SOURCES,decoded,tails,strict=True):
        emitted,tail = synthesis_frame(peers[source],masks,spectrum,previous,export=export)
        outputs.append(emitted+waveform if source==D else emitted)
        new.append(tail)
    return tuple(outputs),tuple(new)


def combine(mix,signals):
    d,b,v = signals
    return torch.stack((d,b,v,mix-((d+b)+v)),1)


def begin(peers,batch,adapter=None):
    base = tuple(x for key in link.SOURCES for x in peers[key].initial_state(batch))
    if adapter is not None and adapter.arm=="previous":
        return (*base,adapter.initial(batch))
    return base


def check_state(peers,adapter,x,states):
    if (x.dtype!=torch.float32 or x.device!=peers[D].analysis_window.device or x.ndim!=3
            or x.size(1)!=2 or x.size(0)<1 or not x.size(-1) or x.size(-1)%H):
        raise ValueError("Expected a positive number of float32 stereo hops")
    if len(states)!=13+int(adapter is not None and adapter.arm=="previous"):
        raise ValueError("Wrong number of streaming states")
    for name,left,right in ((D,0,5),(B,5,9),(V,9,13)):
        m = peers[name]
        m._validate_state(m.state_type(*states[left:right]),x.size(0),x.device)
    if (not torch.equal(states[0],states[5][...,-896:]) or not torch.equal(states[0],states[9])):
        raise ValueError("Histories must belong to the same audio")


def render(peers,adapter,x,states,*,export=False):
    if not export:
        check_state(peers,adapter,x,states)
    encoded,spectrum,wave,later = analyze(peers,x,states,export=export)
    history = None
    if adapter is not None:
        encoded,history = adapter(encoded,states[13] if adapter.arm=="previous" else None)
    outputs,tails = decode(peers,encoded,spectrum,wave,(states[3],states[8],states[12]),export=export)
    physical = states[0][...,-H:] if export else torch.cat((states[0][...,-H:],x),-1)[...,:x.size(-1)]
    updated = (*later[:3],tails[0],*later[4:8],tails[1],*later[9:12],tails[2])
    if history is not None:
        updated += (history,)
    return combine(physical,outputs),updated


class StreamingAdapter(nn.Module):
    """Flat state order follows the independent interface, then optional previous messages."""
    hop_samples = graph_alignment_samples = H
    flush_hops = 1

    def __init__(self, peers, adapter, inspect):
        super().__init__()
        verify(peers)
        inspect(adapter,adapter.arm)
        self.peers = nn.ModuleDict(peers)
        self.adapter = adapter
        self.eval().requires_grad_(False)

    def initial_state(self,batch):
        return begin(self.peers,batch,self.adapter)

    @torch.inference_mode()
    def separate(self,x,block=32768):
        if type(block) is not int or block<128 or block%H or x.ndim!=3 or x.shape[1]!=2 or x.shape[-1]<1:
            raise ValueError("Expected a nonempty stereo recording and aligned block")
        n = x.shape[-1]
        padded = F.pad(x,(0,(-n)%H+H))
        state = self.initial_state(x.size(0))
        pieces = []
        for segment in padded.split(block,-1):
            y,state = self(segment,*state)
            pieces.append(y)
        return torch.cat(pieces,-1)[...,H:n+H]


class StreamingExchange(StreamingAdapter):
    """Communication between band features before mask decoding."""
    def __init__(self,peers,adapter):
        super().__init__(peers,adapter,link.inspect_adapter)

    def forward(self,x,*states):
        return render(self.peers,self.adapter,x,states or self.initial_state(x.size(0)))
