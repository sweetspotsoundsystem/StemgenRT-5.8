"""Listen to the Bass and Vocal specialists while changing only Drums and Other.

A second Drums mask uses the existing same-hop messages. Constrain the
movement along its proposed waveform change in the original 128-sample
stereo hop. Recheck the actual float32 outputs after reconstructing Other.
"""
import math

import torch
from torch.nn import functional as F

from . import specialist_exchange as link, specialist_exchange_stream as stream

SCHEMA = "protected-drum-messages-v1"
H, EDGE = 128, 8
DESIGN_DB, CHECK_DB, AUDIT_DB = .06, .075, .08
RADIUS = 10.**(DESIGN_DB/10.)-1.
CHECK = 10.**(CHECK_DB/10.)
AUDIT = 10.**(AUDIT_DB/10.)


def specification():
    projections = sum(n*w*link.TOTAL for n,w in zip(link.BANDS,link.WIDTHS))
    receiver = 20*link.HIDDEN*(link.TOTAL+96)+20*17*link.MESSAGE
    second_mask = 20*96*96+4*513*96
    return dict(schema=SCHEMA,source_order=[*link.SOURCES,"other"],rate=44100,hop=H,graph_alignment=H,
                flush_hops=1,lookahead_added_samples=0,algorithmic_latency_samples=256,
                edge=EDGE,db=[DESIGN_DB,CHECK_DB,AUDIT_DB],same_samples=["bass","vocals"],
                additional_state_floats=2*H,added_dense_macs_per_hop=projections+receiver+second_mask,
                additional_inverse_transforms=2,training_arm="current",host_qualified=False)


def inspect_adapter(model,arm):
    if arm!="current":
        raise ValueError("Expected the current-hop communication weights")
    parameters = link.inspect_adapter(model,arm)["parameters"]
    return dict(**specification(),training_parameters=parameters)


def drum_features(adapter,bands):
    """Use both original messages and the private Drums vector. Only Drums reads them."""
    out = []
    for i,x in enumerate(bands):
        scale = torch.sqrt(x.square().mean(-1,keepdim=True)+1.e-6)
        if i==0:
            drum_scale = scale
        out.append(adapter.write[i](x/scale))
    vocal = out[2][...,link.PRIVATE:link.PRIVATE+link.MESSAGE]
    bass = adapter.align(out[1][...,link.PRIVATE+link.MESSAGE:],1,0)
    combined = torch.cat((out[0][...,:link.PRIVATE],vocal,bass),dim=-1)
    hidden = F.silu(adapter.read[0](combined)+adapter.identity[0])
    return bands[0]+(.25*drum_scale)*adapter.update[0](hidden)


def envelope(device=None):
    left = [.5-.5*math.cos(math.pi*j/EDGE) for j in range(EDGE)]
    return torch.tensor(left+[1.]*(H-2*EDGE)+left[::-1],device=device,dtype=torch.float32)


def blocks(x):
    """Make the two stereo sample dimensions adjacent for the energy reductions."""
    return x.reshape(*x.shape[:-1],-1,H).transpose(-3,-2)


def flatten(x):
    return x.transpose(-3,-2).flatten(-2)


def energy(x):
    return x.square().sum((-1,-2))


def step_limit(offset,direction):
    """Largest fraction whose new squared distance remains within the design allowance."""
    a = energy(direction)
    b = (offset*direction).sum((-1,-2))
    budget = RADIUS*energy(offset)
    root = torch.sqrt(b.square()+a*budget)
    # For an outward move use the algebraically equivalent expression without cancellation.
    cap = torch.where(b>0,budget/(root+b).clamp_min(1.e-30),(root-b)/a.clamp_min(1.e-30))
    return torch.where(a+2*b<=budget,torch.ones_like(cap),cap.clamp(min=0.,max=1.))


def within(reference,moved):
    power = energy(reference)
    # Preserve silence exactly when a float32 squared norm might underflow.
    safe = (power>=1.e-24)&(energy(moved)<=CHECK*power)
    return safe | (moved==reference).all(dim=-1).all(dim=-1)


def validate(dry,base,proposal,window):
    if (dry.ndim!=3 or dry.size(1)!=2 or dry.size(0)<1 or dry.size(-1)<=0 or dry.size(-1)%H
            or base.shape!=(dry.size(0),4,2,dry.size(-1)) or proposal.shape!=dry.shape or window.shape!=(H,)
            or any(v.device!=dry.device or v.dtype!=torch.float32 for v in (dry,base,proposal,window))):
        raise ValueError("Expected aligned, complete float32 stereo hops")


def protect(dry,base,proposal,window):
    if not torch.jit.is_tracing():
        validate(dry,base,proposal,window)
    x = blocks(dry)
    d,b,v,o = (blocks(base[:,i]) for i in range(4))
    delta = window*(blocks(proposal)-d)
    # Other receives the negative of the Drums change. Negate its two offsets.
    offsets = torch.stack((d,d-x,-o,x-o),dim=1)
    limit = step_limit(offsets,delta[:,None]).amin(1)
    candidate = d+limit[...,None,None]*delta
    other = x-((candidate+b)+v)
    post = torch.stack((candidate,candidate-x,-other,x-other),dim=1)
    valid = within(offsets,post).all(dim=1)
    changed = torch.where(valid[...,None,None],candidate,d)
    return stream.combine(dry,(flatten(changed),base[:,1],base[:,2]))


def protect_all(dry,base,full,window):
    """Diagnostic with two complete sets of masks and one common fraction for all stems."""
    validate(dry,base,full[:,0],window)
    if full.shape!=base.shape or full.device!=base.device or full.dtype!=base.dtype:
        raise ValueError("Mismatched full-message diagnostic")
    x = blocks(dry)[:,None]
    original = blocks(base)
    proposal = window*(blocks(full[:,:3])-original[:,:3])
    all_changes = torch.cat((proposal,-proposal.sum(1,keepdim=True)),dim=1)
    cap = torch.minimum(step_limit(original,all_changes),step_limit(original-x,all_changes)).amin(1)
    moved = original[:,:3]+cap[:,None,:,None,None]*proposal
    result = stream.combine(dry,flatten(moved).unbind(1))
    measured = blocks(result)
    ok = (within(original,measured)&within(original-x,measured-x)).all(1)
    return flatten(torch.where(ok[:,None,:,None,None],measured,original))


def render(peers,adapter,x,states,*,export=False):
    if not export:
        if len(states)!=14 or states[13].shape!=states[3].shape or states[13].device!=x.device or states[13].dtype!=x.dtype:
            raise ValueError("Expected all original states plus a second Drums overlap")
        stream.check_state(peers,None,x,states[:13])
    bands,spectrum,wave,later = stream.analyze(peers,x,states,export=export)
    original,tails = stream.decode(peers,bands,spectrum,wave,(states[3],states[8],states[12]),export=export)
    drum = peers["drums"]
    corrected = drum.backbone.decode_masks(drum_features(adapter,bands))
    changed,tail = stream.synthesis_frame(drum,corrected,spectrum,states[13],export=export)
    dry = (states[0][...,-H:] if export else torch.cat((states[0][...,-H:],x),-1)[...,:x.size(-1)])
    baseline = stream.combine(dry,original)
    output = protect(dry,baseline,changed+wave,envelope(x.device))
    after = (*later[:3],tails[0],*later[4:8],tails[1],*later[9:12],tails[2],tail)
    return output,after


class ProtectedDrums(stream.StreamingAdapter):
    """Independent specialists with a protected second mask and no extra lookahead."""
    additional_states = ("message_drum_overlap",)

    def __init__(self,peers,adapter):
        super().__init__(peers,adapter,inspect_adapter)

    def initial_state(self,batch):
        original = stream.begin(self.peers,batch)
        return (*original,torch.zeros_like(original[3]))

    def forward(self,x,*states):
        return render(self.peers,self.adapter,x,states or self.initial_state(x.size(0)))
