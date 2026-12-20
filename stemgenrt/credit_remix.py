"""Separate bounds on the two physical endpoints for each of the three foregrounds."""
import torch

from . import credit_limits as limits_by_hop
from . import overlap_remix as bank, specialist_exchange_stream as stream

SCHEMA = "credit-source-remix-v1"
ARMS = ("local","joint","instant")
SOURCES, H, RATE = bank.SOURCES,bank.H,bank.RATE
TAPS, L, CUES = bank.TAPS, bank.L, bank.CUES
INPUTS, HIDDEN, CONTEXT = bank.INPUTS, bank.HIDDEN, bank.CONTEXT
taper, limits, signals, route = bank.taper,bank.limits,bank.signals,bank.route
frames, flatten, link = bank.frames,bank.flatten,bank.link
original = bank.original
HISTORY, edge_weights = limits_by_hop.HISTORY,limits_by_hop.edge_weights


def specification(arm):
    if arm not in ARMS:
        raise ValueError("Unknown temporal protection comparison")
    ref = bank.specification("local" if arm=="local" else "joint")
    products = limits_by_hop.PRODUCTS
    state = [*ref["state_floats"],HISTORY*3*2]
    return ref|dict(schema=SCHEMA,arm=arm,edge_samples=limits_by_hop.edges.EDGE,
                    centres=["zero","dry"],history_hops=HISTORY,
                    shared_fraction=limits_by_hop.SHARE if arm!="instant" else 0.,
                    energy_floor=limits_by_hop.EPS,rounding_db=limits_by_hop.ROUND_DB,
                    extra_inner_products=products,state_floats=state,additional_state_floats=sum(state),
                    added_dense_macs_per_hop=ref["added_dense_macs_per_hop"]+2*H*products)


class CreditRemix(bank.OverlapRemix):
    """Use the same eight waveforms and overlap features as the unrestricted filter."""
    def __init__(self,arm):
        specification(arm)
        super().__init__("local" if arm=="local" else "joint")
        self.arm = arm
        self.register_buffer("edges",edge_weights())

    def initial(self,batch):
        x,y = super().initial(batch)
        return x,y,x.new_zeros(batch,HISTORY,3,2)


def inspect_adapter(model,arm):
    if (type(model) is not CreditRemix or model.arm!=arm or model.routing!=route(arm)
            or len(model.filters)!=3 or any(k.out_features!=2*INPUTS*L for k in model.filters)
            or not torch.equal(model.window.cpu(),taper()) or not torch.equal(model.scale.cpu(),limits())
            or not torch.equal(model.edges.cpu(),edge_weights())
            or any(t.dtype!=torch.float32 or not torch.isfinite(t).all() for t in model.parameters())):
        raise ValueError("Changed credit filter bank")
    return dict(**specification(arm),parameters=sum(p.numel() for p in model.parameters()))


def correct(adapter,dry,base,past,weights,history):
    proposal = bank.apply_filters(dry,base,past,weights,adapter.window)
    primary,savings = limits_by_hop.protect(dry,base[:,:3],proposal[:,:3],adapter.edges,
                                              history,adapter.arm!="instant")
    return stream.combine(dry,primary.unbind(1)),savings


def mix(adapter,bands,dry,base,past,previous,history):
    current = adapter(bands,dry,base)
    weights = torch.cat((previous,current),dim=1)
    updated,savings = correct(adapter,dry,base,past,weights,history)
    return updated,base[...,-H:].contiguous(),current[:,-1:].contiguous(),savings


def render(peers,adapter,x,states,*,export=False):
    if not export:
        stream.check_state(peers,None,x,states[:13])
        b = x.size(0)
        if (len(states)!=16 or states[13].shape!=(b,INPUTS,2,H) or states[14].shape!=(b,1,2,3,INPUTS*L)
                or states[15].shape!=(b,HISTORY,3,2) or any(q.device!=x.device or q.dtype!=x.dtype for q in states[13:])):
            raise ValueError("Missing source samples, filter coefficients or endpoint savings")
    bands,dry,base,after = original(peers,x,states,export=export)
    result,last,filters,savings = mix(adapter,bands,dry,base,*states[13:])
    return result,(*after,last,filters,savings)


class StreamingRemix(stream.StreamingAdapter):
    additional_states = ("prior_carriers","prior_filters","endpoint_savings")

    def __init__(self,peers,adapter):
        super().__init__(peers,adapter,inspect_adapter)

    def initial_state(self,batch):
        return (*stream.begin(self.peers,batch),*self.adapter.initial(batch))

    def forward(self,x,*states):
        return render(self.peers,self.adapter,x,states or self.initial_state(x.size(0)))
