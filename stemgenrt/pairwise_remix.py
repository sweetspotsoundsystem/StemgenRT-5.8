"""Pairwise, mixture-preserving exchanges between streaming stem estimates."""
import torch

from . import adaptive_remix as parent, pair_exchange as guard
from . import specialist_exchange as link, specialist_exchange_stream as stream

SCHEMA = "pairwise-remix-v1"
ARMS = ("local","joint","orthogonal")
SOURCES, H, RATE = parent.SOURCES, parent.H, parent.RATE
TAPS, L, CUES = parent.TAPS, parent.L, parent.CUES
BAND, PRIVATE, MESSAGE = parent.BAND, parent.PRIVATE, parent.MESSAGE
HIDDEN, CONTEXT = parent.HIDDEN, parent.CONTEXT
route, taper, limits = parent.route, parent.taper, parent.limits
original, signals = parent.original, parent.signals
matrix_inputs, transfers = parent.matrix_inputs, guard.transfers


def specification(arm):
    if arm not in ARMS:
        raise ValueError("Unknown pairwise filter arm")
    ref = parent.specification("local" if arm=="local" else "joint")
    # The six pairs share all 12 donor filters. Count dot products over both ears.
    # Anchor construction has 2 shared and 12 per pair. Other terms are the
    # four excess products, the span norm for each pair and the final checks.
    products = 2 + 12 * 6 + 5 * 6 + 16 + (7 if arm=="orthogonal" else 0)
    return ref|dict(schema=SCHEMA,arm=arm,allow_parallel=arm!="orthogonal",edge=guard.EDGE,pairs=6,
                   norm_guard_db=guard.MAX_DB,damping=guard.DAMPING,epsilon=guard.EPS,
                   root_margin=guard.ROUND,extra_inner_products=products,
                   added_dense_macs_per_hop=ref["added_dense_macs_per_hop"]+2*H*products)


class PairwiseRemix(parent.AdaptiveRemix):
    """Predict one signed transfer in each direction between every pair of estimates."""
    def __init__(self,arm):
        specification(arm)
        super().__init__("local" if arm=="local" else "joint")
        self.arm = arm
        self.register_buffer("edges",guard.taper())


def inspect_adapter(model,arm):
    if (type(model) is not PairwiseRemix or model.arm!=arm or model.routing!=route(arm)
            or len(model.read)!=3 or any(q.in_features!=CONTEXT+CUES for q in model.read)
            or not torch.equal(model.window.cpu(),taper()) or not torch.equal(model.scale.cpu(),limits())
            or not torch.equal(model.edges.cpu(),guard.taper())
            or any(t.dtype!=torch.float32 or not torch.isfinite(t).all() for t in model.parameters())):
        raise ValueError("Changed pairwise adapter")
    return dict(**specification(arm),parameters=sum(p.numel() for p in model.parameters()))


def blocks(x):
    # Keep the same reduction order for the stereo axis at every callback size.
    return parent.frames(x).reshape(-1,x.size(1),2,H).contiguous()


def correct(adapter,dry,base,past,weights):
    exchanges = transfers(base,past,weights,adapter.window)
    y = guard.transform(blocks(dry[:,None]),blocks(base),exchanges,adapter.edges,adapter.arm!="orthogonal")
    return parent.flatten(y.reshape(dry.size(0),-1,4,2,H))


def mix(adapter,bands,dry,base,past,previous):
    current = adapter(bands,dry,base)
    weights = torch.cat((previous,current),dim=1)
    updated = correct(adapter,dry,base,past,weights)
    return updated,base[...,-H:].contiguous(),current[:,-1:].contiguous()


def render(peers,adapter,x,states,*,export=False):
    if not export:
        stream.check_state(peers,None,x,states[:13])
        b = x.size(0)
        if (len(states)!=15 or states[13].shape!=(b,4,2,H) or states[14].shape!=(b,1,2,3,4*L)
                or any(q.device!=x.device or q.dtype!=x.dtype for q in states[13:])):
            raise ValueError("Missing original samples or previous filter coefficients")
    bands,dry,base,after = original(peers,x,states,export=export)
    result,last,filters = mix(adapter,bands,dry,base,*states[13:])
    return result,(*after,last,filters)


class StreamingRemix(stream.StreamingAdapter):
    additional_states = ("prior_sources","prior_filters")

    def __init__(self,peers,adapter):
        super().__init__(peers,adapter,inspect_adapter)

    def initial_state(self,batch):
        return (*stream.begin(self.peers,batch),*self.adapter.initial(batch))

    def forward(self,x,*states):
        return render(self.peers,self.adapter,x,states or self.initial_state(x.size(0)))
