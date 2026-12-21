"""Compute the two earlier inward and legacy guards from their common projection.

Use the original float64 arithmetic for every projection and certificate.
Data-dependent early exits become masked updates for graph capture.
"""
import torch

from . import inward_protection as inward
from . import solo_mute_protection as source

FRAMES = source.BATCH*source.BLOCK


def guarded_outputs(dry, parent, proposed):
    """Tensor-only operation over the same physical block layout as the two reference functions."""
    base, offsets, radii, delta, gain = source._direction_and_limit(dry, parent, proposed)
    mix = dry[:,None].double()
    power = source._energy(mix)
    coefficient = (base*mix).sum((-1,-2),keepdim=True)/power.clamp_min(1e-300)
    anchor = coefficient*mix
    step = gain*delta
    total = power + source._energy(base).sum(1,keepdim=True)
    relative = (source._energy(step).sum(1,keepdim=True)/total.clamp_min(1e-300)).sqrt()
    retreat = relative.clamp(max=inward.MAX_RETREAT)
    new = parent.clone()
    accepted = torch.zeros_like(retreat,dtype=torch.bool)
    for multiplier in inward.MULTIPLIERS:
        weight = multiplier*retreat
        correction = (1.0-weight)*step + weight*(anchor-base)
        trial = source._restore(dry,base,correction,1.0)
        ok = source._certified(trial,base,offsets,radii)
        new = torch.where(ok & ~accepted,trial,new)
        accepted = accepted | ok
    old = parent.clone()
    accepted = torch.zeros_like(gain,dtype=torch.bool)
    for factor in source.FACTORS[:-1]:
        trial = source._restore(dry,base,delta,gain*factor)
        ok = source._certified(trial,base,offsets,radii)
        old = torch.where(ok & ~accepted,trial,old)
        accepted = accepted | ok
    def check(value):
        return torch.stack(((value != parent).flatten(1).any(1).sum(),
                            (~source._certified(value,base,offsets,radii)).sum()))
    return new, old, torch.stack((check(new),check(old)))


def reframe(x):
    return x.unflatten(-1,(source.BATCH,source.BLOCK)).movedim(-2,0)


def natural(x):
    return x.movedim(0,-2).flatten(-2)


def eager_pair(x, parent, candidate):
    a,first = inward.protect(x,parent,candidate)
    b,second = source.protect(x,parent,candidate)
    return a,b,dict(certificate=first,legacy_certificate=second)


def identity(first, second):
    return first.shape==second.shape and torch.equal(first.contiguous().view(torch.uint8),
                                                     second.contiguous().view(torch.uint8))


class SharedProjection:
    """A private CUDA graph for fixed full blocks. Keep partial blocks on the original path."""
    def __init__(self):
        if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
            raise RuntimeError("No registered GPU for the projection")
        self.stream = torch.cuda.current_stream()
        self.graph = None
        self.replays = self.partial = 0

    def setup(self, x, base, candidate):
        self.inputs = tuple(reframe(f.contiguous().clone()) for f in (x,base,candidate))
        self.side = torch.cuda.Stream()
        self.side.wait_stream(self.stream)
        with torch.cuda.stream(self.side):
            for _ in range(3):
                guarded_outputs(*self.inputs)
        self.stream.wait_stream(self.side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=self.side):
            self.out = guarded_outputs(*self.inputs)
        self.stream.wait_stream(self.side)

    @torch.inference_mode()
    def __call__(self, dry, parent, proposed):
        if (torch.cuda.current_stream()!=self.stream or dry.ndim!=2 or dry.size(0)!=2
                or not 0<dry.size(-1)<=FRAMES or parent.shape!=proposed.shape
                or parent.shape!=(4,*dry.shape)
                or any(t.device!=torch.device("cuda:0") or t.dtype!=torch.float32
                       for t in (dry,parent,proposed))):
            raise ValueError("Expected CUDA float32 blocks from the owning stream")
        if dry.size(-1)!=FRAMES:
            self.partial += 1
            return eager_pair(dry,parent,proposed)
        if self.graph is None:
            self.setup(dry,parent,proposed)
        for t,v in zip(self.inputs,(dry,parent,proposed),strict=True):
            t.copy_(reframe(v))
        self.graph.replay()
        first,second = (natural(t).clone() for t in self.out[:2])
        counts = self.out[2].tolist()
        if any(num for changed,num in counts):
            raise ArithmeticError("A source bound failed")
        for t in (parent,proposed,first,second):
            if not (torch.isfinite(t).all() and torch.equal(t[3],dry-((t[0]+t[1])+t[2]))):
                raise ArithmeticError("Invalid residual or nonfinite audio")
        proof = {name:dict(blocks=source.BATCH,changed_blocks=changed,source_inequalities=source.BATCH*8,
                           violations=0) for name,(changed,_) in zip(("certificate","legacy_certificate"),counts,strict=True)}
        self.replays += 1
        if self.replays<=2:
            a,b,p = eager_pair(dry,parent,proposed)
            if not (identity(a,first) and identity(b,second) and proof==p):
                raise ArithmeticError("First two replay comparisons must match the earlier implementations exactly")
        return first,second,proof
