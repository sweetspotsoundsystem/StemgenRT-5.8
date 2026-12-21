"""CUDA playback and locked comparisons against all original four-panel release waveforms."""
from pathlib import Path
import torch
from torch.nn import functional as F

from . import axis_remix as model, axis_remix_metrics as metrics
from . import axis_remix_data as data
from . import protected_drums_evaluation as study, window_remix_evaluation as previous
from . import specialist_exchange_evaluation as reference
from .peer_readout_training import read,save,sha

DEV, H, require_cuda = data.DEVICE,model.H,data.require_cuda


aligned,audit_playback = previous.aligned,previous.audit_playback


@torch.no_grad()
def render(p,peers,adapters,dry,audit):
    require_cuda(p)
    if (tuple(adapters)!=model.ARMS or dry.device!=DEV or dry.dtype!=torch.float32
            or dry.shape not in ((1,2,data.LENGTH),(1,2,data.SAMPLES))):
        raise ValueError("Expected the three matched file models and a registered CUDA passage")
    base = data.original(peers,dry,lambda:require_cuda(p),previous.check_release if audit else None).contiguous()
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


@torch.no_grad()
def moving_evidence(raw,truth,start):
    """Store GPU sums before any fader move. No training helper is used.

    The eight rows per output are consecutive stereo groups. Each row
    includes three squared norms, three cross products and two direct
    checks on the sums. Other is defined as the residual of the same dry
    recording in the reference and the estimates.
    """
    if (tuple(raw)!=metrics.METHODS or type(start) is not int or start<0 or start%512
            or truth.shape!=(1,4,2,start+data.SAMPLES) or truth.dtype!=torch.float32
            or any(t.shape!=truth.shape or t.dtype!=truth.dtype or t.device!=truth.device
                   for t in raw.values())):
        raise ValueError("Expected complete aligned stereo examples")
    errors = torch.cat([t[:,:3,:,start:] for t in raw.values()]).double()-truth[:,:3,:,start:].double()
    d,b,v = errors.reshape(len(raw),3,2,8,8192).unbind(1)
    totals = [t.sum(dim=(1,3)) for t in (d*d,b*b,v*v,d*b,d*v,b*v,(d+b+v).square(),(d-b+v).square())]
    packed = torch.stack(totals,-1)
    if not torch.isfinite(packed).all():
        raise ArithmeticError("Nonfinite interval error sums")
    energy = totals[0]+totals[1]+totals[2]
    for s,ref in ((1.,totals[6]),(-1.,totals[7])):
        implied = energy+2.*(s*totals[3]+totals[4]+s*totals[5])
        if ((implied-ref).abs()>2.e-9*energy+1.e-12).any():
            raise ArithmeticError("Inconsistent interval error sums")
    return dict(zip(raw,packed.tolist(),strict=True))


@torch.no_grad()
def axis_evidence(raw,wave,truth,start):
    """Measure the centered and width parts of each squared error independently.

    Half the energy of the channel sum equals the energy of sending the
    usual mono average to both speakers. Its complement is the energy of
    the channel difference sent with opposite signs at half amplitude.
    Record three foreground pair sums for reconstructing fader movements.
    """
    if (tuple(raw)!=metrics.METHODS or type(start) is not int or start<0 or truth.requires_grad
            or truth.ndim!=4 or truth.shape[:3]!=(1,4,2) or truth.size(-1)<=start
            or wave.shape!=truth[:,0].shape or truth.dtype!=torch.float32
            or any(t.device!=truth.device or t.dtype!=truth.dtype or t.requires_grad
                   for t in (wave,*raw.values()))
            or any(t.shape!=truth.shape for t in raw.values())):
        raise ValueError("Expected aligned stereo excerpts and a fixed reference")
    def energy(x):
        l,r = x.unbind(-2)
        values = .5*torch.stack(((l+r).square().sum(-1),(l-r).square().sum(-1)),-2)
        power = x.square().sum((-1,-2))
        if not (torch.isfinite(values).all() and torch.allclose(
                values.sum(-2),power,rtol=2.e-10,atol=1.e-13)):
            raise ArithmeticError("Stereo and mono energies disagree")
        return values
    target = truth[...,start:].double()
    inputs = torch.cat((wave[:,None,:,start:].double(),target),dim=1)
    errors = torch.cat([t[...,start:] for t in raw.values()]).double()-target
    d,b,v,_ = errors.unbind(1)
    all_errors = torch.cat((errors,torch.stack((d+b,d+v,b+v),1)),dim=1)
    return dict(reference=energy(inputs)[0].tolist(),
                errors=dict(zip(raw,energy(all_errors).tolist(),strict=True)))


def rhythm_energy(raw,truth,start):
    return fader_evidence(raw,truth,start)[0]


@torch.no_grad()
def distance_check(raw,wave,start,*,activity=False):
    """Check finished waveforms in float64 without sharing projection code or targets."""
    if (tuple(raw)!=metrics.METHODS or type(start) is not int or start<0 or start%512
            or wave.shape!=(1,2,start+data.SAMPLES) or wave.dtype!=torch.float32
            or any(t.shape!=(1,4,2,wave.size(-1)) or t.dtype!=wave.dtype or t.device!=wave.device
                   for t in raw.values())):
        raise ValueError("Incomplete output interval for the foreground distance check")
    x = wave[0,:,start:].double()
    estimates = torch.stack([z[0,:3,:,start:] for z in raw.values()]).double()
    # The order is method, anchor (input then zero), foreground, block.
    def power(a):
        return a.reshape(len(raw),3,2,128,512).square().sum(dim=(2,4))
    values = torch.stack((power(estimates-x),power(estimates)),dim=1)
    if not torch.isfinite(values).all():
        raise ArithmeticError("Nonfinite foreground energy")
    energy = values[0,1]
    allowed = torch.stack([energy,energy,energy])
    cap = torch.stack([values[0,0].expand_as(allowed),allowed],dim=1)
    ratio = (values[1:]+1.e-24)/(cap+1.e-24)
    peaks = ratio.amax(dim=(2,3)).tolist()
    tolerance = 10.**(.0051/10.)
    if not (torch.isfinite(ratio).all() and (ratio<=tolerance).all()):
        raise ArithmeticError("Realized foreground distances exceeded the registered tolerance")
    output = dict(zip(model.ARMS,peaks,strict=True))
    if not activity:
        return output
    # Any growth beyond the registered tolerance also fails the check above.
    _,main,split = (values[1:,1]+1.e-24)>tolerance*(energy+1.e-24)
    counts = torch.stack((main,split,main&split,main&~split,split&~main),dim=-1).sum(1)
    return output,counts.tolist()


@torch.no_grad()
def measure(p,peers,adapters,x,target,start,audit,*,vocal_levels=None):
    require_cuda(p)
    wave,truth = x.to(DEV),target.to(DEV)
    raw = render(p,peers,adapters,wave,audit)
    measurements = reference.measured(wave,truth,raw,start)
    ratios,usage = distance_check(raw,wave,start,activity=True)
    measurements["maximum_ratios"],measurements["ceiling_activity"] = ratios,usage
    measurements["rhythm_energy"],measurements["mixed_energy"] = fader_evidence(raw,truth,start)
    # Singles explicitly set this flag. Deck transitions omit the flag.
    if vocal_levels is None or vocal_levels is True:
        measurements["axis_energy"] = axis_evidence(raw,wave,truth,start)
        measurements["moving_energy"] = moving_evidence(raw,truth,start)
    if vocal_levels:
        measurements["vocal_energy"] = {k:float(y[0,2,:,start:].contiguous().double().square().sum())
                                        for k,y in raw.items()}
    return measurements


def score(p,h,out,peers,adapters):
    require_cuda(p)
    if (out/"result.json").exists():
        raise ValueError("Evaluation has already finished")
    endpoint = sha(out/"endpoint.json")
    prior = read(p["frozen_result"]["path"])
    if sha(p["frozen_result"]["path"])!=p["frozen_result"]["sha256"]:
        raise ValueError("Changed comparison")
    def verify(record,relative,pair):
        previous.check_previous(p,prior,record,relative)
    groups,duos,files,repeat = study.paired_rows(p,h,out,peers,adapters,metadata=dict(endpoint_sha256=endpoint),
                                                 check=verify,measure=measure)
    data.verify_parents(peers)
    require_cuda(p)
    result = metrics.report(groups,duos)
    axes = metrics.axis_report(groups,duos)
    if len(files)!=319 or len(repeat)!=8 or sha(out/"endpoint.json")!=endpoint:
        raise ArithmeticError("Incomplete scoring or changed endpoint")
    require_cuda(p)
    save(out/"result.json",dict(plan_sha256=h,endpoint_sha256=endpoint,files=files,repeats=repeat,
          outcomes=result,optimizer_updates=p["optimizer_updates"],repeated_updates=p["repeated_updates"],
          physical_inputs=5110,transition_inputs=424,replayed_inputs=104,artists=213,artist_pairs=106,
          previous_measurements=5110,full_stream_checks=40,device="cuda:0",exact_residual=True,host_qualified=False,
          file_playback=True,zero_flush_samples=model.DELAY,live_input=False,
          mixed_energy_order=list(metrics.MOVE_ORDER),distance_comparisons=5110*128*3*6,
          activity_order=metrics.RULE['ceiling_audit'],activity_blocks=5110*128*3,
          axes=axes,axis_views=426+424,axis_order=metrics.RULE["axis_audit"],
          interval_products=(426+424)*4*8*8,interval_samples=8192,
          interval_views=["natural","fade","cut"]))
    print("Completed file comparison",sha(out/"result.json"),result["screen"],result["commercial"],flush=True)
