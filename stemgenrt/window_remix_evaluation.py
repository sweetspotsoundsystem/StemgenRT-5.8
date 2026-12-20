"""CUDA playback and locked comparisons against all original four-panel release waveforms."""
from pathlib import Path
import torch
from torch.nn import functional as F

from . import window_remix as model, window_remix_metrics as metrics
from . import window_remix_data as data
from . import protected_drums_evaluation as study
from . import specialist_exchange_evaluation as reference
from .peer_readout_training import read,save,sha

DEV, H, require_cuda = data.DEVICE,model.H,data.require_cuda


def check_release(peers,x,before,y,after):
    reference._audit_step(peers,{},x,{"release":before},{"release":y},{"release":after})


def aligned(net,dry,original,*,group=None):
    """The file ends at the last scored sample. Flush both input streams using zeros."""
    if group is not None and (type(group) is not int or group<1):
        raise ValueError("Need a positive number of windows")
    if dry.size(-1)%model.STEP or dry.size(-1)<model.STEP:
        raise ValueError("Only complete, nonempty file groups are scored")
    wave,stems = (F.pad(x,(0,model.DELAY)) for x in (dry,original))
    size = group*model.STEP if group else wave.size(-1)
    state = net.initial(dry.size(0))
    parts = []
    for x,z in zip(wave.split(size,-1),stems.split(size,-1),strict=True):
        y,state = net(x,z,*state)
        parts.append(y)
    return torch.cat(parts,-1)[...,model.DELAY:].contiguous(),state


def audit_playback(net,dry,original,y,states):
    """Change the partition and compare all samples and all five histories."""
    check,after = aligned(net,dry,original,group=8)
    for a,b in zip((y,*states),(check,*after),strict=True):
        if not torch.allclose(a,b,rtol=3.e-4,atol=5.e-5):
            raise ArithmeticError("Different file partition changed a correction or state")


@torch.no_grad()
def render(p,peers,adapters,dry,audit):
    require_cuda(p)
    if (tuple(adapters)!=model.ARMS or dry.device!=DEV or dry.dtype!=torch.float32
            or dry.shape not in ((1,2,data.LENGTH),(1,2,data.SAMPLES))):
        raise ValueError("Expected the three matched file models and a registered CUDA passage")
    base = data.original(peers,dry,lambda:require_cuda(p),check_release if audit else None).contiguous()
    result = dict(release=base)
    for key,net in adapters.items():
        require_cuda(p)
        y,states = aligned(net,dry,base)
        if any(not torch.isfinite(t).all() for t in states):
            raise ArithmeticError("Nonfinite file state")
        if audit:
            audit_playback(net,dry,base,y,states)
        result[key] = y
    for y in result.values():
        if (y.shape!=(1,4,2,dry.size(-1)) or not torch.isfinite(y).all()
                or not torch.equal(y[:,3],dry-((y[:,0]+y[:,1])+y[:,2]))):
            raise ArithmeticError("Wrong waveform or residual")
    return result


def fader_evidence(raw,truth,start):
    """Measure six real directions in one pass through the three stereo foreground errors."""
    if (tuple(raw)!=metrics.METHODS or type(start) is not int or start<0 or truth.requires_grad
            or truth.ndim!=4 or truth.size(0)!=1 or truth.size(1)!=4 or truth.size(2)!=2
            or truth.size(-1)<=start or truth.dtype!=torch.float32
            or any(t.shape!=truth.shape or t.device!=truth.device or t.dtype!=truth.dtype
                   or t.requires_grad for t in raw.values())):
        raise ValueError("Matched stereo estimates required")
    errors = torch.cat([t[:,:3,:,start:] for t in raw.values()]).double()-truth[:,:3,:,start:].double()
    d,b,v = errors.unbind(1)
    power = lambda x: x.square().sum((-1,-2))
    contrast = .5*power(d-b)
    common = .5*power(d+b)
    original = power(d)+power(b)
    if not (torch.isfinite(original).all() and torch.allclose(common+contrast,original,rtol=2.e-10,atol=1.e-12)):
        raise ArithmeticError("Inconsistent Drums and Bass error energies")
    # Measure each sum directly, before combining error energies in the report.
    moves = torch.stack([power(s) for s in (d+v,b+v,d+b+v,d-b+v)],dim=1)
    if not torch.isfinite(moves).all():
        raise ArithmeticError("Nonfinite fader measurements")
    rhythm = torch.stack((contrast,common),dim=1)
    return tuple(dict(zip(raw,t.tolist(),strict=True)) for t in (rhythm,moves))


def rhythm_energy(raw,truth,start):
    return fader_evidence(raw,truth,start)[0]


@torch.no_grad()
def measure(p,peers,adapters,x,target,start,audit,*,vocal_levels=False):
    require_cuda(p)
    wave,truth = x.to(DEV),target.to(DEV)
    raw = render(p,peers,adapters,wave,audit)
    measurements = reference.measured(wave,truth,raw,start)
    measurements["rhythm_energy"],measurements["mixed_energy"] = fader_evidence(raw,truth,start)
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
          previous_measurements=5110,full_stream_checks=40,device="cuda:0",exact_residual=True,host_qualified=False,
          file_playback=True,zero_flush_samples=model.DELAY,live_input=False,
          mixed_energy_order=list(metrics.MOVE_ORDER)))
    print("Completed file comparison",sha(out/"result.json"),result["screen"],result["commercial"],flush=True)
