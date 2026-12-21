"""CUDA playback and locked comparisons against all original four-panel release waveforms."""
from pathlib import Path
import torch
from torch.nn import functional as F

from . import credit_remix as model, credit_remix_metrics as metrics
from . import credit_remix_data as data
from . import protected_drums_evaluation as study
from . import specialist_exchange_stream as stream, specialist_exchange_evaluation as reference
from .peer_readout_training import read,save,sha

DEV, H, require_cuda = data.DEVICE,model.H,data.require_cuda


def begin(peers,adapters,batch):
    state = stream.begin(peers,batch)
    return dict(release=state,**{k:(*state,*net.initial(batch)) for k,net in adapters.items()})


def step(peers,adapters,x,states,*,audit=False):
    """Only the incumbent uses the recurrent models. Pass unmodified results to every arm."""
    bands,dry,original,after = model.original(peers,x,states["release"])
    signals,updated = dict(release=original[:,:4].contiguous()),dict(release=after)
    for key,net in adapters.items():
        signal,previous,weights,savings = model.mix(net,bands,dry,original,*states[key][13:])
        signals[key] = signal
        updated[key] = (*after,previous,weights,savings)
    if audit:
        reference._audit_step(peers,adapters,x,states,signals,updated,playback=model.render)
    return signals,updated


@torch.no_grad()
def render(p,peers,adapters,dry,audit):
    require_cuda(p)
    if (tuple(adapters)!=model.ARMS or dry.device!=DEV or dry.dtype!=torch.float32
            or dry.shape not in ((1,2,data.LENGTH),(1,2,data.SAMPLES))):
        raise ValueError("Expected the three matched filters and the registered physical CUDA passage")
    states = begin(peers,adapters,1)
    chunks = {k:[] for k in metrics.METHODS}
    for x in F.pad(dry,(0,H)).split(data.base.BLOCK,-1):
        require_cuda(p)
        signals,states = step(peers,adapters,x,states,audit=audit)
        for k,signal in signals.items():
            chunks[k].append(signal)
    result = {k:torch.cat(parts,-1)[...,H:] for k,parts in chunks.items()}
    for y in result.values():
        if (y.shape!=(1,4,2,dry.size(-1)) or not torch.isfinite(y).all()
                or not torch.equal(y[:,3],dry-((y[:,0]+y[:,1])+y[:,2]))):
            raise ArithmeticError("Wrong waveform or residual")
    if any(not torch.isfinite(v).all() for s in states.values() for v in s):
        raise ArithmeticError("Nonfinite filter or model state")
    return result


def prefix(x):
    """Inclusive scan using a fixed addition tree on CPU or CUDA."""
    stride = 1
    while stride<x.size(1):
        x = x+torch.cat((torch.zeros_like(x[:,:stride]),x[:,:-stride]),dim=1)
        stride*=2
    return x


def check_bounds(raw,dry):
    """Audit the two risks for each foreground over every prefix from empty state."""
    if (tuple(raw)!=metrics.METHODS or dry.dtype!=torch.float32 or dry.ndim!=3
            or min(dry.shape)<1 or dry.size(1)!=2 or dry.size(-1)%H
            or any(y.shape!=(dry.size(0),4,2,dry.size(-1)) or y.dtype!=torch.float32
                   or y.device!=dry.device or y.requires_grad for y in raw.values())):
        raise ValueError("Expected matched physical outputs")
    x = model.frames(dry[:,None].double())
    def measured(y):
        raw = model.frames(y[:,:3].double())
        return torch.stack([t.square().sum((-1,-2)) for t in (raw,raw-x)],dim=-1)
    baseline = measured(raw["release"])
    energies = torch.cat([baseline,*(measured(raw[k]) for k in model.ARMS)])
    totals = prefix(energies).reshape(4,dry.size(0),-1,3,2)
    ref = totals[0]
    alt = totals[1:]
    factor = 10.**(.025/10.)
    if not torch.all(alt<=ref*factor+1.e-30):
        raise ArithmeticError("A foreground exceeded its prefix allowance")
    if not torch.all(measured(raw["instant"])<=baseline*factor+1.e-30):
        raise ArithmeticError("The instantaneous control exceeded its per-hop limit")
    peak = (alt/ref.clamp_min(1.e-30)).amax((1,2)).flatten(1)
    return dict(hops=int(dry.size(-1)//H),worst=peak.tolist())


def rhythm_energy(raw,truth,start):
    """Preserve the kick and bass balance diagnostic separately from the primary screen."""
    if (tuple(raw)!=metrics.METHODS or type(start) is not int or start<0 or truth.requires_grad
            or truth.ndim!=4 or truth.size(0)!=1 or truth.size(1)!=4 or truth.size(2)!=2
            or truth.size(-1)<=start or truth.dtype!=torch.float32
            or any(t.shape!=truth.shape or t.device!=truth.device or t.dtype!=truth.dtype
                   or t.requires_grad for t in raw.values())):
        raise ValueError("Matched stereo estimates required")
    errors = torch.cat([t[:,:2,:,start:] for t in raw.values()]).double()-truth[:,:2,:,start:].double()
    d,b = errors.unbind(1)
    power = lambda x: x.square().sum((-1,-2))
    contrast = .5*power(d-b)
    common = .5*power(d+b)
    original = power(d)+power(b)
    if not (torch.isfinite(original).all() and torch.allclose(common+contrast,original,rtol=2.e-10,atol=1.e-12)):
        raise ArithmeticError("Inconsistent Drums and Bass error energies")
    return dict(zip(raw,torch.stack((contrast,common),dim=1).tolist(),strict=True))


@torch.no_grad()
def measure(p,peers,adapters,x,target,start,audit,*,vocal_levels=False):
    require_cuda(p)
    wave,truth = x.to(DEV),target.to(DEV)
    raw = render(p,peers,adapters,wave,audit)
    measurements = reference.measured(wave,truth,raw,start)
    measurements["rhythm_energy"] = rhythm_energy(raw,truth,start)
    measurements["prefix_bounds"] = check_bounds(raw,wave)
    if vocal_levels:
        measurements["vocal_energy"] = {k:float(y[0,2,:,start:].contiguous().double().square().sum())
                                        for k,y in raw.items()}
    return measurements


def check_previous(p,previous,record,relative):
    path = Path(p["frozen_result"]["path"]).parent/(relative+".gz")
    if sha(path)!=previous["files"][relative+".gz"] or p["input_bindings"].get(str(path))!=sha(path):
        raise ValueError("Missing or changed historical measurements")
    ref = study.compressed(path)
    if ref["plan_sha256"]!=p["transfer_source"]["sha256"] or ref["endpoints"]!=previous["endpoints"]:
        raise ValueError("Different transfer study")
    study.compare(record,ref,("release",))


def score(p,h,out,peers,adapters):
    require_cuda(p)
    if (out/"result.json").exists():
        raise ValueError("Evaluation has already finished")
    endpoint = sha(out/"endpoint.json")
    prior = read(p["frozen_result"]["path"])
    if sha(p["frozen_result"]["path"])!=p["frozen_result"]["sha256"]:
        raise ValueError("Changed comparison")
    def verify(record,relative,pair):
        check_previous(p,prior,record,relative)
    groups,duos,files,repeat = study.paired_rows(p,h,out,peers,adapters,metadata=dict(endpoint_sha256=endpoint),
                                                 check=verify,measure=measure)
    data.verify_parents(peers)
    require_cuda(p)
    result = metrics.report(groups,duos)
    if len(files)!=319 or len(repeat)!=8 or sha(out/"endpoint.json")!=endpoint:
        raise ArithmeticError("Incomplete scoring or changed endpoint")
    require_cuda(p)
    save(out/"result.json",dict(plan_sha256=h,endpoint_sha256=endpoint,files=files,repeats=repeat,
          outcomes=result,optimizer_updates=p["optimizer_updates"],repeated_updates=p["repeated_updates"],
          physical_inputs=5110,transition_inputs=424,replayed_inputs=104,artists=213,artist_pairs=106,
          previous_measurements=5110,full_stream_checks=40,device="cuda:0",exact_residual=True,host_qualified=False))
    print("Completed credit comparison",sha(out/"result.json"),result["screen"],result["commercial"],flush=True)
