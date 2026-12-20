"""Predict two corrections from specialist features, then check the returned physical hop."""
import copy
import math

import torch
from torch import nn

from . import rhythm_sum as rule, pair_protection as protection

ARMS = ("joint","direct","feasible_joint","feasible_direct")
WIDTH = 64
CONTROL_WIDTH = 16
MEMORY = (192, 160, 192)
FEATURES = sum(MEMORY) + 6*6 + 2*6
HOP = rule.HOP


def features(mix, stems, memory):
    """One feature row per hop. Normalize correlations jointly across stereo."""
    x = torch.cat((mix[:, None], stems, stems[:, 0:1]+stems[:, 1:2]), 1)
    frames = x.unflatten(-1, (-1, HOP)).permute(0, 3, 1, 2, 4)
    derivative = (frames[..., 1:] - frames[..., :-1]).square().mean((-1, -2))
    stereo = frames.flatten(-2)
    power = stereo.square().mean(-1)
    scale = power.sum(-1, keepdim=True).clamp_min(1.e-10)
    log_levels = torch.log1p(1000. * torch.cat((power, derivative), dim=-1) / scale)
    normalized = stereo / (power[..., None] * (2*HOP)).clamp_min(1.e-12).sqrt()
    coherence = normalized @ normalized.transpose(-1, -2)
    return torch.cat((memory, log_levels, coherence.flatten(-2)), dim=-1)


def carriers(stems):
    """Split each source into a low-passed signal and its exact complement."""
    low = rule.lowpass(stems)
    return torch.cat((low, stems-low), dim=1)


def interpolate(values, previous=None):
    # (batch, hops, channels) to (batch, channels, samples).
    if previous is None:
        previous = values[:, :1]
    past = torch.cat((previous, values[:, :-1]), dim=1)
    angle = torch.arange(1, HOP+1, device=values.device, dtype=values.dtype) * (math.pi/HOP)
    alpha = .5 - .5 * angle.cos()
    z = past[..., None] + (values-past)[..., None] * alpha
    return z.transpose(1, 2).flatten(-2)


def decode(gains, basis):
    return (gains.unflatten(1, (2,8))[:,:,:,None] * basis[:,None]).sum(2)


class Guide(nn.Module):
    """Small band-gain changes on Drums and Bass with exactly zero output at initialization."""

    def __init__(self, *, device=None):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(FEATURES, WIDTH, device=device), nn.SiLU(),
                                 nn.Linear(WIDTH, WIDTH, device=device), nn.SiLU(),
                                 nn.Linear(WIDTH, CONTROL_WIDTH, device=device))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def coefficients(self, entries):
        return .5*self.net(entries).tanh()

    def forward(self, entries, basis):
        return decode(interpolate(self.coefficients(entries)), basis)

    def specification(self):
        return dict(parameters=sum(t.numel() for t in self.parameters()),
                    dense_macs_per_hop=sum(t.in_features*t.out_features for t in self.modules()
                                           if isinstance(t,nn.Linear)),
                    memory_widths=list(MEMORY), inputs=FEATURES, outputs=CONTROL_WIDTH,
                    required_host_step="finish_hop", additional_frames=0, timing_qualified=False)


def paired_heads(device, *, arms=ARMS):
    initial = Guide(device=device)
    return nn.ModuleDict({name:copy.deepcopy(initial) for name in arms})


def propose(mix, stems, changes):
    if changes.shape != stems[:,:2].shape or changes.dtype != stems.dtype or changes.device != stems.device:
        raise ValueError("Require two aligned stereo changes")
    return rule.pack(mix, stems[:,0]+changes[:,0], stems[:,1]+changes[:,1], stems[:,2])


def finish_hop(dry, stems, changes, samples=HOP, *, protect=protection.protect):
    """Mandatory playback stage after the exported predictor. Ignore the unused padded suffix."""
    if (dry.ndim != 3 or dry.shape[1:] != (2,HOP) or type(samples) is not int or not 1 <= samples <= HOP
            or stems.shape != (len(dry),4,2,HOP) or changes.shape != (len(dry),2,2,HOP)):
        raise ValueError("Expect one physical hop and a valid sample count")
    x,y,z = (s[...,:samples] for s in (dry,stems,changes))
    return protect(x,y,propose(x,y,z))


def render(mix, stems, memory, model):
    """Stream reference on complete hops with a zero-state start."""
    if (mix.ndim != 3 or mix.size(1) != 2 or not mix.size(-1) or mix.size(-1)%HOP
            or stems.shape != (len(mix),4,2,mix.size(-1))
            or memory.shape != (len(mix),mix.size(-1)//HOP,sum(MEMORY))
            or any(t.device != mix.device or t.dtype != torch.float32 for t in (mix,stems,memory))):
        raise ValueError("Need aligned specialist outputs and final recurrent states")
    delta = model(features(mix,stems,memory), carriers(stems))
    return protection.protect(mix,stems,propose(mix,stems,delta))


class Step(nn.Module):
    """The exported graph supplies proposals to finish_hop. Reset the three states once per stream."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        powers = rule.POLE ** torch.arange(HOP,dtype=torch.float64)
        self.register_buffer("powers", powers.float())
        self.register_buffer("inverse", powers.reciprocal().float())

    def initial(self, batch=1):
        return (self.powers.new_zeros((batch,4,2,1)), self.powers.new_zeros((batch,1,CONTROL_WIDTH)),
                self.powers.new_zeros((batch,1,1)))

    def forward(self, mix, stems, memory, prior_low, prior_controls, ready):
        low = ((stems*self.inverse).cumsum(-1)*(1.-rule.POLE)+prior_low*rule.POLE)*self.powers
        basis = torch.cat((low,stems-low),1)
        controls = self.model.coefficients(features(mix,stems,memory))
        previous = torch.where(ready>0.,prior_controls,controls)
        corrections = decode(interpolate(controls,previous),basis)
        return corrections, low[..., -1:], controls, torch.ones_like(ready)
