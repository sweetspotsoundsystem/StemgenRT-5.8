"""Filter the unmodified source waveforms at two sample rates.

A shared temporal network reads four signed inputs independently in each ear.
No past correction or target is an input. The seven layers have the same
parameters and state layout in all arms. Temporal spacing changes in the
compact control. The original separator retains its one-hop alignment.
"""
import torch
from torch import nn
from torch.nn import functional as F

from . import adaptive_remix as parent
from . import specialist_exchange_stream as stream

SCHEMA = "dilated-source-remix-v1"
ARMS = ("local","joint","compact")
SOURCES,H,RATE = parent.SOURCES,parent.H,parent.RATE
link,TAPS,L = parent.link,parent.TAPS,parent.L
PRIVATE,MESSAGE,HIDDEN = parent.PRIVATE,parent.MESSAGE,parent.HIDDEN
route,original,signals = parent.route,parent.original,parent.signals
taper,limits = parent.taper,parent.limits
apply_filters,matrix_inputs = parent.apply_filters,parent.matrix_inputs
WIDTH,SPAN,POINTS = 24,16,8
SPACING = (1,2,4,8,16,32,64)
STEPS,KEEP = 2*sum(SPACING),32
LIMIT,EPS = .5,1.e-12


def specification(arm):
    if arm not in ARMS:
        raise ValueError("Unknown temporal filter")
    ref = parent.specification("local" if arm=="local" else "joint")
    lags = [1]*len(SPACING) if arm=="compact" else list(SPACING)
    # Count each stereo projection, layer and readout, plus the coefficient generators.
    extra = 2*POINTS*(4*WIDTH+3*len(SPACING)*WIDTH**2+3*WIDTH)+3*HIDDEN*WIDTH
    state = [*ref["state_floats"],2*STEPS*WIDTH,3*2]
    return ref|dict(schema=SCHEMA,arm=arm,temporal_width=WIDTH,spacing=lags,
                samples_per_group=SPAN,groups_per_hop=POINTS,normalized_groups=1+2*sum(lags),
                temporal_limit=LIMIT,temporal_floor=EPS,shared_between_ears=True,
                state_floats=state,additional_state_floats=sum(state),
                added_dense_macs_per_hop=ref["added_dense_macs_per_hop"]+extra)


def compress(base):
    """Group sixteen samples and scale both channels together using the current hop."""
    y = parent.frames(base)
    level = torch.sqrt(y.square().mean((-1,-2)).sum(-1).clamp_min(EPS))
    groups = y.reshape(*y.shape[:-1],POINTS,SPAN).mean(-1)
    normalized = groups/level[:,:,None,None,None]
    return normalized.permute(0,3,1,4,2).flatten(2,3).contiguous()


def strength(dry,base,gate):
    """Cap each generated waveform at half the smaller RMS of the source and dry hop."""
    levels = parent.frames(base).square().mean((-1,-2))
    limit = parent.frames(dry[:,None]).square().mean((-1,-2))
    return LIMIT*torch.sqrt(torch.minimum(levels[:,:,:3],limit))*gate


def fractions():
    return torch.arange(1,SPAN+1,dtype=torch.float32)/SPAN


def synthesize(temporal,readout,cap,previous,ramp):
    """Emit one knot at the end of every group and interpolate from its predecessor.

    Constrain the old knot with the current cap as well. Silence or a closed
    activity gate therefore clears the temporal adjustment without a tail.
    """
    b,t = readout.shape[:2]
    samples = temporal.reshape(b,2,t,POINTS,WIDTH).permute(0,2,4,1,3).flatten(3)
    knots = torch.tanh(readout@samples).reshape(b,t,3,2,POINTS)*cap[...,None,None]
    before = torch.cat((previous,knots[:,:-1,:,:,-1]),dim=1)
    left = torch.maximum(torch.minimum(before,cap[...,None]),-cap[...,None])
    prior = torch.cat((left.unsqueeze(-1),knots[...,:-1]),dim=-1)
    curve = prior.unsqueeze(-1)*(1.-ramp)+knots.unsqueeze(-1)*ramp
    return parent.flatten(curve.flatten(-2)),knots[:,-1:,:,:,-1].contiguous()


def correct(dry,base,previous,weights,low,window):
    fixed = apply_filters(dry,base,previous,weights,window)
    return stream.combine(dry,(fixed[:,:3]+low).unbind(1))


class DilatedRemix(parent.AdaptiveRemix):
    """Predict independent low-rate waveform readouts with a common physical encoder."""
    def __init__(self,arm):
        info = specification(arm)
        super().__init__("local" if arm=="local" else "joint")
        self.arm = arm
        self.spacing = tuple(info["spacing"])
        self.input = nn.Linear(4,WIDTH,bias=False)
        self.blocks = nn.ModuleList(nn.Linear(3*WIDTH,WIDTH,bias=False) for _ in SPACING)
        self.output = nn.ModuleList(nn.Linear(HIDDEN,WIDTH) for _ in SOURCES)
        for layer in self.output:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.register_buffer("ramp",fractions())

    def initial(self,batch):
        return (*super().initial(batch),self.window.new_zeros(batch,2,STEPS,WIDTH),
                self.window.new_zeros(batch,1,3,2))

    def temporal(self,grouped,memory):
        """Read only layer inputs. Allocate identical history slots in every version."""
        if not torch.jit.is_tracing():
            if (grouped.ndim!=4 or grouped.size(1)!=2 or grouped.size(3)!=4 or min(grouped.shape)<1
                    or memory.shape!=(grouped.size(0),2,STEPS,WIDTH)
                    or any(x.dtype!=torch.float32 or x.device!=self.window.device for x in (grouped,memory))):
                raise ValueError("Expected normalized stereo groups and per-layer memory")
        z = self.input(grouped)
        later = []
        offset = 0
        for layer,span,d in zip(self.blocks,SPACING,self.spacing,strict=True):
            slots = 2*span
            prior = torch.cat((memory[:,:,offset:offset+slots],z),dim=2)
            offset += slots
            later.append(prior[:,:,-slots:])
            joined = torch.cat((z,prior[:,:,slots-d:-d],prior[:,:,slots-2*d:-2*d]),dim=-1)
            z = z+.5*torch.tanh(layer(joined))
        return z,torch.cat(later,dim=2)

    def coefficients(self,bands,dry,base):
        if not torch.jit.is_tracing():
            self.check(bands,dry,base)
        physical,gate = signals(dry,base)
        messages = []
        for x,layer,write in zip(bands,self.encode,self.write,strict=True):
            normal = x/torch.sqrt(x.square().mean(-1,keepdim=True)+1.e-6)
            messages.append(F.silu(write(F.silu(layer(normal)).flatten(-2))))
        rows,controls = [],[]
        for i,left,right in self.routing:
            hidden = torch.cat((messages[i][...,:PRIVATE],messages[left][...,PRIVATE:PRIVATE+MESSAGE],
                                messages[right][...,PRIVATE+MESSAGE:],physical),dim=-1)
            h = F.silu(self.read[i](hidden))
            raw = self.filters[i](h)
            rows.append(raw.reshape(raw.size(0),raw.size(1),2,4,L))
            controls.append(self.output[i](h))
        bank = torch.tanh(torch.stack(rows,dim=3))*self.scale*gate[:,:,None,:,None,None]
        return bank.flatten(-2),torch.stack(controls,dim=2),strength(dry,base,gate)

    def forward(self,bands,dry,base):
        return self.coefficients(bands,dry,base)[0]


def inspect_adapter(model,arm):
    spec = specification(arm)
    if (type(model) is not DilatedRemix or model.arm!=arm or model.routing!=route(arm)
            or model.spacing!=tuple(spec["spacing"]) or len(model.blocks)!=len(SPACING)
            or not torch.equal(model.ramp.cpu(),fractions())
            or not torch.equal(model.window.cpu(),taper()) or not torch.equal(model.scale.cpu(),limits())
            or any(t.dtype!=torch.float32 or not torch.isfinite(t).all() for t in model.parameters())):
        raise ValueError("Changed filter bank or sample spacing")
    return spec|dict(parameters=sum(p.numel() for p in model.parameters()))


def mix(adapter,bands,dry,base,past,previous,memory,prior):
    current,readout,cap = adapter.coefficients(bands,dry,base)
    temporal,next_memory = adapter.temporal(compress(base),memory)
    adjust,last = synthesize(temporal,readout,cap,prior,adapter.ramp)
    weights = torch.cat((previous,current),dim=1)
    updated = correct(dry,base,past,weights,adjust,adapter.window)
    return updated,base[...,-H:].contiguous(),current[:,-1:].contiguous(),next_memory,last


def render(peers,adapter,x,states,*,export=False):
    if not export:
        stream.check_state(peers,None,x,states[:13])
        b = x.size(0)
        if (len(states)!=17 or states[13].shape!=(b,4,2,H) or states[14].shape!=(b,1,2,3,4*L)
                or states[15].shape!=(b,2,STEPS,WIDTH) or states[16].shape!=(b,1,3,2)
                or any(q.device!=x.device or q.dtype!=x.dtype for q in states[13:])):
            raise ValueError("Missing input, coefficients, temporal history or previous samples")
    bands,dry,base,after = original(peers,x,states,export=export)
    result,*next_adapter = mix(adapter,bands,dry,base,*states[13:])
    return result,(*after,*next_adapter)


class StreamingRemix(stream.StreamingAdapter):
    additional_states = ("prior_sources","prior_filters","prior_activations","prior_knots")

    def __init__(self,peers,adapter):
        super().__init__(peers,adapter,inspect_adapter)

    def initial_state(self,batch):
        return (*stream.begin(self.peers,batch),*self.adapter.initial(batch))

    def forward(self,x,*states):
        return render(self.peers,self.adapter,x,states or self.initial_state(x.size(0)))
