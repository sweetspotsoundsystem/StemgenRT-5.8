"""Compare cross-stem attention with and without joint recurrent adaptation.

The three workers always receive the same stereo stream. Their recurrent
weights can be trained through all four estimated waveforms. Loading a
candidate replaces those weights in place on a private copy. Neither
additional recurrent layers nor separate instrument signals are required.
"""
import copy

import torch
from torch import nn
from torch.nn import functional as F

from . import band_state_remix as model, band_state_remix_data as data
from . import stem_attention_remix_training as warm, worker_remix_training as earlier
from .peer_readout_training import read, sha

SCHEMA = "recurrent-screen-v1"
ARMS = ("global", "rotated", "aligned", "joint")
BLOCKS = (*ARMS,"recurrent")
BENCHMARKS = ("release","workers","start")
H = model.H
PRE = data.PRE
WARM = data.WARM
N = data.SAMPLES
FAMILIES = ("local","global_memory")
SEEDS = {"start":warm, "workers":earlier}


def route(arm):
    if arm not in ARMS:
        raise ValueError("Unknown comparison arm")
    return "local" if arm=="rotated" else "joint"


def specification(arm):
    spec = model.specification(route(arm))
    if (spec["algorithmic_latency_samples"]!=255 or spec["graph_alignment_samples"]!=127
            or spec["hop_samples"]!=128 or spec["lookahead_added_samples"]
            or spec["extra_queue_samples"] or spec["added_buffer_samples"]
            or not spec["embedded_inline_output"] or spec["sample_rate"]!=44100):
        raise ValueError("Expected the live embedded stereo implementation")
    return dict(arm=arm, live=spec, local_state=arm!="global",
                adapted_grus=12 if arm=="joint" else 0, extra_live_parameters=0)


def initial_head(start,arm):
    """Preserve every trained coefficient and initialize new projections at zero."""
    model.base.inspect_adapter(start,"joint")
    head = model.BandStateRemix(route(arm)).to(start.window.device)
    missing,extra = head.load_state_dict(start.state_dict(),strict=False)
    if extra or missing!=[f"local.{i}.weight" for i in range(3)] or any(
            torch.count_nonzero(a.weight) for a in head.local):
        raise ValueError("Different stem attention initialization")
    model.inspect_adapter(head,route(arm))
    return head


def recurrent(peers):
    """Collect the existing GRUs by reference, without copying data or creating a new layer."""
    if tuple(peers)!=model.SOURCES:
        raise ValueError("Changed worker order")
    result = nn.ModuleDict()
    for k in model.SOURCES:
        child = peers[k].backbone
        group = nn.ModuleDict()
        for key in FAMILIES:
            layers = getattr(child,key)
            if len(layers)!=2 or any(type(m) is not nn.GRU or not m.batch_first
                    or m.num_layers!=1 or m.bidirectional or m.dropout!=0. for m in layers):
                raise ValueError("Expected two single-layer causal GRUs")
            group[key] = layers
        result[k] = group
    if len(tuple(result.parameters()))!=48:
        raise ValueError("Shared or missing recurrent parameters")
    return result


def seed_head(p,name,device):
    """Read a registered final EMA, with both the endpoint and its recovery file bound."""
    from pathlib import Path
    if name not in SEEDS:
        raise ValueError("Unrecognized starting model")
    pin = p["seeds"][name]
    plan = Path(pin["path"])
    folder = plan.parent/"records"
    if (sha(plan)!=pin["sha256"] or any(sha(f)!=p["input_bindings"][str(f)]
            for f in (plan,folder/"endpoint.json",folder/"recovery.pt"))
            or read(plan)["parent_hashes"]!=data.RELEASE):
        raise ValueError("The seed or its parent workers changed")
    return SEEDS[name].load_adapters(folder,pin["sha256"],device)["joint"]


def check_branch(arm,net):
    if arm=="recurrent":
        if (type(net) is not nn.ModuleDict or tuple(net)!=model.SOURCES
                or any(tuple(layers)!=FAMILIES for layers in net.values())
                or len(tuple(net.parameters()))!=48
                or any(t.dtype!=torch.float32 or not torch.isfinite(t).all() for t in net.parameters())):
            raise ValueError("Invalid recurrent weights")
    else:
        model.inspect_adapter(net,route(arm))
        if arm=="global" and any(torch.count_nonzero(m.weight) for m in net.local):
            raise ValueError("The global control received local observations")


def context(peers,dry,start,guard,*,exchange=None):
    """Warm the recurrent state, then expose the current call's private information.

    The scored crop needs eight preceding synthesis hops. The first one
    comes from the call starting one hop later than the corresponding input.
    Only the warm-up is detached. All later hops retain recurrent gradients.
    """
    if (dry.ndim!=3 or dry.size(0)<1 or dry.size(1)!=2 or dry.dtype!=torch.float32
            or dry.requires_grad or dry.size(-1)%H or type(start) is not int
            or not PRE<=start<dry.size(-1) or start%H):
        raise ValueError("Expected complete aligned stereo hops with enough warm-up")
    guard()
    split = start-PRE+H
    with torch.no_grad():
        states = model.stream.begin(peers,dry.size(0))
        for part in dry[...,:split].split(data.base.BLOCK,-1):
            guard()
            states = model.original(peers,part,states,exchange=exchange)[3]
    guard()
    current = F.pad(dry[...,split:],(0,H))
    memory,aligned,raw,_ = model.original(peers,current,states,exchange=exchange)
    physical = dry[...,start-PRE:]
    if (not torch.equal(physical,aligned) or raw.shape!=(dry.size(0),8,2,physical.size(-1))
            or memory.shape!=(dry.size(0),physical.size(-1)//H+1,model.VALUES)):
        raise ArithmeticError("Changed input, memory or synthesis alignment")
    return memory[:,1:],raw,physical


def refine(rows,head,arm):
    memory,raw,dry = rows
    if arm=="release":
        return raw[:,:4,:,PRE:]
    if arm in ("start","workers"):
        memory = memory[...,:model.base.VALUES]
    elif arm=="global":
        width = model.base.VALUES
        memory = torch.cat((memory[...,:width],torch.zeros_like(memory[...,width:])),dim=-1)
    elif arm not in ARMS:
        raise ValueError("Unknown screen arm")
    if arm in ARMS and head.arm!=route(arm):
        raise ValueError("Misrouted frequency control")
    return data.cached.predict(None,(memory,raw,dry),head)


def live_model(peers,arm,head,weights=None):
    """Rebuild a private deployment model. The original specialists stay unchanged."""
    model.stream.verify(peers)
    check_branch(arm,head)
    if (arm=="joint")!=(weights is not None):
        raise ValueError("Joint deployment requires its own recurrent checkpoint")
    copy_peers = copy.deepcopy(peers)
    if weights is not None:
        check_branch("recurrent",weights)
        recurrent(copy_peers).load_state_dict(weights.state_dict(),strict=True)
    return model.StreamingRemix(copy_peers,copy.deepcopy(head).eval().requires_grad_(False)).eval()
