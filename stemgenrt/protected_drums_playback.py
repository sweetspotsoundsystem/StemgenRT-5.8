"""Compare the same frozen waveforms with source subsets and per-hop protection."""
import torch
from torch.nn import functional as F

from . import mask_competition as masks
from . import protected_drums as branch, protected_drums_metrics as metric
from . import specialist_exchange_data as base, specialist_exchange_stream as stream
from . import specialist_exchange_evaluation as band_eval

H, DEV = branch.H,base.DEVICE
RAW = ("release","current","local","joint")
SAFES = ("local_safe","drums_safe","all_safe")


def variants(dry,signals):
    """All eight possible source sets share the same measured, sample-aligned dry input."""
    original,full = signals["release"],signals["current"]
    window = branch.envelope(dry.device)
    result = {}
    for index,name in enumerate(metric.SUBSETS):
        if index in (0,7):
            result[name] = signals[name]
        else:
            selected = [(full if (index>>k)&1 else original)[:,k] for k in range(3)]
            result[name] = stream.combine(dry,selected)
    result.update(local=signals["local"],joint=signals["joint"])
    change = window*branch.blocks(full[:,0]-original[:,0])
    proposed = original[:,0]+branch.flatten(change)
    result["taper"] = stream.combine(dry,[proposed,original[:,1],original[:,2]])
    for name,key in (("local_safe","local"),("drums_safe","current")):
        result[name] = branch.protect(dry,original,signals[key][:,0],window)
    result["all_safe"] = branch.protect_all(dry,original,full,window)
    if tuple(result)!=metric.METHODS:
        raise ValueError("Mismatched intervention set")
    return result


def check_protection(dry,result):
    """Check actual float32 estimates with double precision sample reductions."""
    ref = result["release"]
    signals = torch.stack([result[k] for k in SAFES],0)
    if (not torch.equal(signals[:2,:,1:3],ref[:,1:3].unsqueeze(0).expand(2,-1,-1,-1,-1))
            or any(not torch.equal(signals[...,i::H],ref[...,i::H].unsqueeze(0).expand_as(signals[...,i::H]))
                   for i in (0,H-1))):
        raise ArithmeticError("Untouched samples changed")
    def power(x):
        t = x.unfold(-1,H,H)
        return t.square().sum(-1).sum(-2)
    upper = []
    for target in (0.,dry.double()[:,None]):
        old = power(ref.double()-target)
        new = power(signals.double()-target)
        if not torch.all(new<=old*branch.AUDIT):
            raise ArithmeticError("A real output exceeded its per-hop bound")
        ratio = torch.where(old>0.,new/old.clamp_min(1.e-200),torch.zeros_like(new))
        upper.append(ratio.flatten(1).amax(-1))
    return dict(zip(SAFES,torch.stack(upper,1).tolist(),strict=True))


def raw_step(peers,adapters,x,states):
    origin = states["release"]
    bands,spec,wave,later = stream.analyze(peers,x,origin)
    original = masks.decode(peers,bands)
    physical = torch.cat((origin[0][...,-H:],x),-1)[...,:x.size(-1)]
    result,after = {},{}
    for arm in RAW:
        state = states[arm]
        if arm=="release":
            adjusted = original
        elif arm=="joint":
            adjusted = masks.tensors(adapters[arm](masks.vectors(original),masks.stereo(spec)))
        else:
            hidden,_ = adapters[arm](bands)
            adjusted = masks.decode(peers,hidden)
        signals,tails = stream.synthesize(peers,adjusted,spec,wave,(state[3],state[8],state[12]))
        result[arm] = stream.combine(physical,signals)
        after[arm] = (*later[:3],tails[0],*later[4:8],tails[1],*later[9:12],tails[2])
    return result,after


def check_step(peers,adapters,x,states,result,after):
    band_eval._audit_step(peers,{k:adapters[k] for k in ("local","current")},x,states,result,after)
    separate,expected = masks.render(peers,adapters["joint"],x,states["joint"])
    if (not torch.equal(result["joint"],separate)
            or any(not torch.equal(a,b) for a,b in zip(expected,after["joint"],strict=True))):
        raise ArithmeticError("The mask model changed under shared computation")
    inp = (*states["release"],states["current"][3])
    protected,saved = branch.render(peers,adapters["current"],x,inp)
    dry = torch.cat((states["release"][0][...,-H:],x),-1)[...,:x.size(-1)]
    check = variants(dry,result)
    if (not torch.equal(protected,check["drums_safe"]) or
            any(not torch.equal(a,b) for a,b in zip(saved,(*after["release"],after["current"][3]),strict=True))):
        raise ArithmeticError("Drums-only deployment differs from the full comparison")


@torch.no_grad()
def render(p,peers,adapters,dry,audit):
    base.require_cuda(p)
    if (tuple(adapters)!=RAW[1:] or dry.device!=DEV or dry.dtype!=torch.float32
            or dry.shape[:2]!=(1,2) or dry.size(-1) not in (base.LENGTH,base.SAMPLES)):
        raise ValueError("Unexpected CUDA input or missing frozen readout")
    states = {arm:stream.begin(peers,1) for arm in RAW}
    chunks = {k:[] for k in RAW}
    for x in F.pad(dry,(0,H)).split(base.BLOCK,-1):
        base.require_cuda(p)
        signals,next_states = raw_step(peers,adapters,x,states)
        if audit:
            check_step(peers,adapters,x,states,signals,next_states)
        states = next_states
        for k in RAW:
            chunks[k].append(signals[k])
    signals = {k:torch.cat(v,-1)[...,H:] for k,v in chunks.items()}
    result = variants(dry,signals)
    if any(not torch.isfinite(v).all() for s in states.values() for v in s):
        raise ArithmeticError("Nonfinite state")
    return result


def switching(error,outputs):
    """Describe how often a fixed candidate reduces summed Drums and Other error.

    Use references *after* playback. No part of this diagnostic selects emitted
    audio, a model, a training example or a threshold for promotion.
    """
    names = ("release","taper","drums_safe")
    indices = [metric.INDEX[k] for k in names]
    # Shape [proposal, role, hop]. Use the two sources together to keep
    # their sum fixed. Work directly from the measured differences.
    per_hop = error[indices,0][:,(0,3)].reshape(3,2,2,-1,H).square().sum((2,4))
    original = outputs["release"][:,0].double()
    moves = torch.stack([outputs[k][:,0].double()-original for k in names[1:]])
    power = moves.square().flatten(1).sum(1)
    report = {k:dict(change_energy=v,intervals={}) for k,v in zip(names[1:],power.tolist(),strict=True)}
    for width in metric.INTERVALS:
        pooled = per_hop.reshape(3,2,-1,width//H).sum(-1)
        difference = pooled[0:1]-pooled[1:]
        better = difference.sum(1)>0.
        tied = difference.sum(1)==0.
        possible = torch.where(better[:,None],pooled[1:],pooled[0:1]).sum(-1)
        values = torch.cat((better.sum(1,keepdim=True),tied.sum(1,keepdim=True),possible),1)
        for name,(improved,equal,d,o) in zip(names[1:],values.tolist(),strict=True):
            report[name]["intervals"][str(width)] = dict(improved=int(improved),equal=int(equal),error=[d,o])
    return report


def measurements(x,truth,raw,start,*,vocal_levels=False):
    dry,target = x[...,start:],truth[...,start:]
    outputs = {k:v[...,start:] for k,v in raw.items()}
    all_values = torch.stack(tuple(outputs.values()),dim=0)
    if (tuple(outputs)!=metric.METHODS or all_values.shape!=(len(metric.METHODS),1,4,2,base.SAMPLES)
            or target.shape!=all_values[0].shape or dry.shape!=target[:,0].shape
            or not torch.isfinite(all_values).all() or not torch.isfinite(target).all()
            or not torch.equal(all_values[:,:,3],dry-((all_values[:,:,0]+all_values[:,:,1])+all_values[:,:,2]))):
        raise ArithmeticError("Wrong playback, alignment or residual")
    bounds = check_protection(dry,outputs)
    error = all_values.double()-target.double()
    def energy(n):
        def reduce(y):
            return y[..., :n].contiguous().double().square().sum((-1,-2))
        return dict(mix=float(reduce(dry)[0]),target=reduce(target)[0].tolist(),
                    error=dict(zip(metric.METHODS,reduce(error)[:,0].tolist(),strict=True)))
    record = dict(input=base.digest([x]),aligned=base.digest([dry,target]),
                  outputs={k:base.digest([outputs[k]]) for k in RAW},
                  bounds=bounds,whole=energy(base.SAMPLES),first=energy(4096))
    if vocal_levels:
        record["switching"] = switching(error,outputs)
        levels = all_values[:,0,2].double().square().sum((-1,-2))
        record["vocal_energy"] = dict(zip(metric.METHODS,levels.tolist(),strict=True))
    return record


def measure(p,peers,adapters,x,target,start,audit,*,vocal_levels=False):
    base.require_cuda(p)
    wave,truth = x.to(DEV),target.to(DEV)
    raw = render(p,peers,adapters,wave,audit)
    return measurements(wave,truth,raw,start,vocal_levels=vocal_levels)
