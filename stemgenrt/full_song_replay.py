"""CUDA replay of the fixed complete-song evaluation, with an unmodified eager control."""
from copy import copy, deepcopy
import hashlib
from time import monotonic

import numpy as np
import torch

from . import concurrent_origins as origins
from . import cuda_block_replay as graphs
from . import inward_protected_full_songs as full
from . import rate_shift_ensemble as ensemble
from . import shared_block_protection as masks

SCHEDULES = ("eager","serial","two","four","packed")
LANES = {"two":2, "four":4, "packed":4}
BLOCK = full.BLOCK
ARMS = full.ARMS


def packed_model(model):
    """Only change parameter storage layout in a private, frozen copy."""
    duplicate = deepcopy(model)
    if duplicate.training or any(t.requires_grad for t in duplicate.parameters()):
        raise ValueError("Use a frozen model")
    for child in duplicate.modules():
        if isinstance(child,torch.nn.GRU):
            child.flatten_parameters()
    before, after = model.state_dict(), duplicate.state_dict()
    if (tuple(before)!=tuple(after) or any(not graphs.identical(t,after[k]) for k,t in before.items())):
        raise ArithmeticError("Packing altered a parameter or buffer")
    return duplicate


def packed_renderer(original):
    result = copy(original)
    result.peers = {k:packed_model(v) for k,v in original.peers.items()}
    result.expert = packed_model(original.expert)
    return result


class Engine:
    def __init__(self,renderer,key):
        if key not in SCHEDULES:
            raise ValueError("Unknown frozen replay schedule")
        self.key = key
        self.source = renderer
        self.guard = None if key=="eager" else masks.SharedProjection()
        self.multi = None
        self.stream = None
        if key=="serial":
            self.stream = graphs.captured_renderer(renderer)
        elif key in LANES:
            model = packed_renderer(renderer) if key=="packed" else renderer
            self.multi = origins.Concurrent(model,lanes=LANES[key])

    def counters(self):
        if self.key=="eager":
            return {}
        lanes = [graphs.counters(self.stream)] if self.stream is not None else self.multi.counters()
        return dict(lanes=lanes,guard_replays=self.guard.replays,guard_partial=self.guard.partial)

    def members(self,dry):
        if self.multi is not None:
            return self.multi.members(dry)
        model = self.source if self.stream is None else self.stream
        return full.members(dry, model.render)

    def measure(self,wave,refs,weights,*,expected=None):
        full.allowed(self.source.plan)
        if self.key=="eager":
            if expected is not None:
                raise ValueError("Use the unchanged original control for timing only")
            return full.measure(wave,refs,self.source.render,weights)
        return fast_measure(self,wave,refs,weights,expected)

    def timed(self,wave,refs,weights,*,expected=None):
        torch.cuda.synchronize()
        t = monotonic()
        result = self.measure(wave,refs,weights,expected=expected)
        torch.cuda.synchronize()
        return result,monotonic()-t


def chunks(dry,single,released,reverse,weights,guard):
    """Identical centered convolution, block offset, summation and rounding schedule."""
    if weights.device.type!="cuda":
        raise ValueError("The calibration must be on the registered GPU")
    for at in range(0,dry.shape[-1],BLOCK):
        end = min(dry.shape[-1],at+BLOCK)
        left = max(0,at-full.fusion.HALF)
        right = min(dry.shape[-1],end+full.fusion.HALF)
        first,last = at-left,end-left
        base = torch.from_numpy(released[...,left:right]).cuda()
        m = torch.from_numpy(dry[...,left:right]).cuda()
        extra = torch.from_numpy(reverse[...,left:right]).cuda()
        components = full.direction.bands(base,extra,first,last)
        raw = full.direction.estimate(m,base,components,weights,first,last)
        x = m[...,first:last]
        parent = base[...,first:last]
        proposed,legacy,proof = guard(x,parent,raw)
        values = dict(original=torch.from_numpy(single[...,at:end]).cuda(),released=parent,raw=raw,
                      inward=proposed,legacy=legacy)
        for y in values.values():
            if not torch.isfinite(y).all() or not torch.equal(y[3],x-((y[0]+y[1])+y[2])):
                raise ArithmeticError("Nonfinite stem or inconsistent residual")
        yield at, end, values, proof


def check_baselines(single,released,expected):
    """Verify all eight original stereo waveform digests from the first complete-song study."""
    for key,actual in (("original",single),("offset",released)):
        if len(actual)!=4 or [hashlib.sha256(np.ascontiguousarray(x)).hexdigest() for x in actual]!=expected[key]:
            raise ArithmeticError("Changed full-length "+key+" waveform")


@torch.inference_mode()
def fast_measure(engine,wave,refs,weights,expected=None):
    dry = ensemble.checked_mix(wave.numpy())
    single,released,reverse = engine.members(dry)
    if expected is not None:
        check_baselines(single,released,expected)
    energy = torch.zeros((),device="cuda",dtype=torch.float64)
    power = torch.zeros(4,device="cuda",dtype=torch.float64)
    errors = {name:torch.zeros_like(power) for name in ARMS}
    hashes = full.audio_digest()
    certs = {key:dict(changed_blocks=0,blocks=0,source_inequalities=0,violations=0)
             for key in ("certificate","legacy_certificate")}
    for at,end,estimates,proofs in chunks(dry,single,released,reverse,weights,engine.guard):
        if at%(BLOCK*16)==0:
            full.allowed(engine.source.plan)
        for key,record in certs.items():
            for k in record:
                record[k] += proofs[key][k]
        part = slice(at,end)
        mix = wave[:,part].to("cuda",torch.float64)
        truth = torch.stack([torch.zeros_like(mix) if ref is None else ref[:,part].to("cuda",torch.float64)
                             for ref in refs])
        energy += mix.square().sum()
        power += truth.square().sum((-1,-2))
        for arm,y in estimates.items():
            errors[arm] += (truth-y.double()).square().sum((-1,-2))
            on_host = y.cpu().numpy()
            for stem,channels in enumerate(hashes[arm]):
                for ch,digest in enumerate(channels):
                    digest.update(np.ascontiguousarray(on_host[stem,ch]))
    return dict(frames=dry.shape[1],mix_energy=energy.item(),target_energy=power.tolist(),
                errors={k:v.tolist() for k,v in errors.items()},
                hashes={k:[[d.hexdigest() for d in c] for c in h] for k,h in hashes.items()},
                exact_residual=True,**certs)


def matching(estimate, reference):
    """Hash every channel of all five systems. Require identical numerical records as well."""
    for kind in ARMS:
        if estimate["hashes"][kind]!=reference["hashes"][kind]:
            raise ArithmeticError("Waveform mismatch for "+kind)
    if estimate!=reference:
        raise ArithmeticError("Changed reference errors, signal powers or protection counts")


def selection(timings,schedules=SCHEDULES):
    """Only already verified candidates may enter this table. Use equal weight per timing case."""
    if (tuple(timings)!=schedules or schedules[0]!="eager" or len(timings["eager"])<3
            or any(len(v)!=len(timings["eager"]) or any(u<=0 or not np.isfinite(u) for u in v)
                   for v in timings.values())):
        raise ValueError("Expected complete paired positive timings")
    speed = {name:float(np.median(np.array(timings["eager"])/np.array(times)))
             for name,times in timings.items()}
    winner = max(speed,key=speed.get)
    return (winner if speed[winner]>=1.20 else None),speed
