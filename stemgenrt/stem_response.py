"""Paired physical input attenuation and four-stem response for the live separator.

Each example is independently separated from a stereo mixture. The
selected instrument and ground truth are available only in training and
in offline diagnostics. They never enter the streaming model.
"""
import copy

import torch
from torch import nn

from . import recurrent_screen as core

SCHEMA = "physical-stem-response-v1"
ARMS = ("direct","response")
SOURCES = (*core.model.SOURCES,"other")
H = core.H
LEVEL = .5
FLOOR = .001
SCALE = .1
WEIGHT = .20
WORKER_VALUES = 7866572
HEAD_VALUES = 35736
TOTAL_VALUES = WORKER_VALUES+HEAD_VALUES


def geometry(arm):
    if arm not in ARMS:
        raise ValueError("Unknown paired objective")
    return dict(arm=arm,live=core.model.specification("joint"),trainable=TOTAL_VALUES,
                worker_parameters=WORKER_VALUES,adapter_parameters=HEAD_VALUES,
                independent_stereo_input=True,extra_inputs=0,extra_live_parameters=0)


def route(step):
    """Balance independently of the existing mute and solo labels."""
    if type(step) is not int or not 1<=step<=140:
        raise ValueError("Expected a one-based update number on the registered page")
    first = (step-1)%4
    return first,(first+2)%4


def paired(dry,target,indices):
    """Build two additional stereo examples including the complete pre-roll.

    Preserve the original mix exactly for the four primary examples. For
    the two additional examples subtract half one reference, preserving
    every other stem and any difference between their sum and the mix.
    """
    if (dry.ndim!=3 or dry.shape[:2]!=(4,2) or min(dry.shape)<1
            or target.shape!=(4,4,2,dry.shape[-1]) or dry.shape[-1]%H
            or any(x.dtype!=torch.float32 or x.requires_grad or x.device!=dry.device for x in (dry,target))
            or type(indices) is not tuple or len(indices)!=2 or any(type(j) is not int or not 0<=j<4 for j in indices)
            or indices[1]!=(indices[0]+2)%4):
        raise ValueError("Expected two ordinary stereo inputs with controls and their labels")
    levels = target.new_zeros(2,4,1,1)
    levels[0,indices[0]] = 1.-LEVEL
    levels[1,indices[1]] = 1.-LEVEL
    difference = target[::2]*levels
    attenuated = dry[::2]-difference.sum(1)
    return torch.cat((dry,attenuated)),difference


def weights(dry,difference):
    """Normalize by the physical change and downweight inaudible or absent sources."""
    if (dry.ndim!=3 or dry.shape[:2]!=(2,2) or dry.shape[-1]<1
            or difference.shape!=(2,4,2,dry.shape[-1])
            or any(x.requires_grad or x.dtype!=torch.float32 or x.device!=dry.device for x in (dry,difference))):
        raise ValueError("Incompatible dry signal and change label")
    whole = dry.square().mean((-1,-2))
    changed = difference.square().sum(1).mean((-1,-2))
    active = changed>torch.maximum(whole*(1.-LEVEL)**2*FLOOR,torch.full_like(whole,1.e-12))
    denom = (changed+SCALE*whole).clamp_min(1.e-10)
    return active.to(dry.dtype)/denom


def quadratic(a,b,scale,arm):
    """Keep the same diagonal weights. Only the response arm uses the cross term."""
    if (arm not in ARMS or a.ndim!=4 or a.shape[:3]!=(2,4,2) or not a.size(-1)
            or a.shape!=b.shape or scale.shape!=(2,) or scale.requires_grad
            or a.dtype not in (torch.float32,torch.float64)
            or any(v.dtype!=a.dtype or v.device!=a.device for v in (b,scale))):
        raise ValueError("Expected two aligned batches of four stereo errors")
    power = a.square()+b.square() if arm=="direct" else (a-b).square()
    return .5*(scale*power.sum(1).mean((-1,-2))).mean()


def additional(output,target,dry,difference,arm):
    if (output.ndim!=4 or output.shape!=(6,4,2,target.shape[-1]) or target.shape!=output[:4].shape
            or target.device!=output.device or dry.shape!=target[:,0].shape
            or difference.shape!=target[::2].shape or target.requires_grad
            or target.dtype!=output.dtype or difference.device!=output.device):
        raise ValueError("Expected two base pairs followed by two attenuated estimates")
    a = output[:4:2]-target[::2]
    b = output[4:]-(target[::2]-difference)
    return quadratic(a,b,weights(dry[::2],difference),arm)


def private(peers,start):
    """Create a separate copy of every existing worker and the aligned head."""
    core.model.stream.verify(peers)
    group = nn.ModuleDict({"head":core.initial_head(start,"joint"),
                           "workers":nn.ModuleDict(copy.deepcopy(peers))})
    if (sum(v.numel() for v in group["workers"].parameters())!=WORKER_VALUES
            or sum(v.numel() for v in group["head"].parameters())!=HEAD_VALUES
            or sum(v.numel() for v in group.parameters())!=TOTAL_VALUES):
        raise ValueError("Unexpected trainable parameter count")
    return group


def assemble(group):
    """Assemble an inference-only streaming separator from an already independent copy."""
    if type(group) is not nn.ModuleDict or tuple(group)!=("head","workers"):
        raise ValueError("Both the adapted workers and their own output stage are required")
    peers = dict(group["workers"].items())
    core.model.stream.verify(peers)
    head = group["head"]
    core.model.inspect_adapter(head,"joint")
    if (head.training or any(v.requires_grad or not torch.isfinite(v).all() for v in group.parameters())
            or sum(p.numel() for p in group.parameters())!=TOTAL_VALUES):
        raise ValueError("Expected finite frozen worker and attention weights")
    return core.model.StreamingRemix(peers,head).eval()
