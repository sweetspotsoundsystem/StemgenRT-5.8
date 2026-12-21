"""Ask both sides of each source pair which corrections the original audio needs."""
import torch
from torch import nn
from torch.nn import functional as F

from . import adaptive_remix as parent
from . import specialist_exchange_stream as stream


SCHEMA = "spill-remix-v1"
ARMS = ("local","joint","latent")
link, signals = parent.link,parent.signals
SOURCES, H, RATE = parent.SOURCES, parent.H, parent.RATE
BAND, PRIVATE, MESSAGE = parent.BAND,parent.PRIVATE,parent.MESSAGE
HIDDEN, CUES, CONTEXT = parent.HIDDEN,parent.CUES,parent.CONTEXT
TAPS, L = parent.TAPS,parent.L
PAIRS = ((0,1),(0,2),(1,2))
# Each speaker reports about its previous and next neighbor in that order.
TOPICS = ((1,0),(0,2),(2,1))
LAGS = (0,32)
route, taper, limits = parent.route,parent.taper,parent.limits
original, mix, render = parent.original,parent.mix,parent.render
matrix_inputs, apply_filters = parent.matrix_inputs,parent.apply_filters


def specification(arm):
    if arm not in ARMS:
        raise ValueError("Unknown spill readout")
    spec = parent.specification("local" if arm=="local" else "joint")
    extra = len(SOURCES)*(CONTEXT+CUES)*2*MESSAGE
    return spec|dict(schema=SCHEMA,arm=arm,pairs=[list(x) for x in PAIRS],
                report_topics=[list(x) for x in TOPICS],report_lags=list(LAGS),
                report_width=MESSAGE,supervised_reports=arm!="latent",
                added_dense_macs_per_hop=spec["added_dense_macs_per_hop"]+extra)


def receive(reports,i,private):
    """Both sides estimate the same pair of residuals in the same channel order."""
    if private:
        return reports[i][0],reports[i][1]
    return reports[(i-1)%3][1],reports[(i+1)%3][0]


class SpillRemix(parent.AdaptiveRemix):
    """Only the originating specialist and the common waveform cues determine a report."""
    def __init__(self,arm):
        specification(arm)
        super().__init__("local" if arm=="local" else "joint")
        self.arm = arm
        self.speak = nn.ModuleList(nn.Linear(CONTEXT+CUES,2*MESSAGE) for _ in SOURCES)

    def exchange(self,bands,dry,base):
        if not torch.jit.is_tracing():
            self.check(bands,dry,base)
        physical,gate = parent.signals(dry,base)
        private,reports = [],[]
        for x,encode,write,speak in zip(bands,self.encode,self.write,self.speak,strict=True):
            normal = x/torch.sqrt(x.square().mean(-1,keepdim=True)+1.e-6)
            context = F.silu(write(F.silu(encode(normal)).flatten(-2)))
            private.append(context[...,:PRIVATE])
            signed = torch.tanh(speak(torch.cat((context,physical),dim=-1)))
            reports.append((signed[...,:MESSAGE],signed[...,MESSAGE:]))
        weights = []
        for i,read in enumerate(self.read):
            left,right = receive(reports,i,self.arm=="local")
            row = torch.cat((private[i],left,right,physical),dim=-1)
            raw = self.filters[i](F.silu(read(row)))
            weights.append(raw.reshape(raw.size(0),raw.size(1),2,4,L))
        coeff = torch.tanh(torch.stack(weights,dim=3))*self.scale
        coeff = coeff*gate[:,:,None,:,None,None]
        return coeff.flatten(-2),reports

    def forward(self,bands,dry,base):
        return self.exchange(bands,dry,base)[0]


def inspect_adapter(model,arm):
    if (type(model) is not SpillRemix or model.arm!=arm or model.routing!=route(arm)
            or not torch.equal(model.window.cpu(),taper()) or not torch.equal(model.scale.cpu(),limits())
            or len(model.speak)!=3 or any(x.in_features!=CONTEXT+CUES or x.out_features!=2*MESSAGE
                                         for x in model.speak)
            or any(t.dtype!=torch.float32 or not torch.isfinite(t).all() for t in model.parameters())):
        raise ValueError("Changed spill report or filter bank")
    return dict(**specification(arm),parameters=sum(p.numel() for p in model.parameters()))


class StreamingRemix(stream.StreamingAdapter):
    additional_states = ("prior_sources","prior_filters")

    def __init__(self,peers,adapter):
        super().__init__(peers,adapter,inspect_adapter)

    def initial_state(self,batch):
        return (*stream.begin(self.peers,batch),*self.adapter.initial(batch))

    def forward(self,x,*states):
        return render(self.peers,self.adapter,x,states or self.initial_state(x.size(0)))
