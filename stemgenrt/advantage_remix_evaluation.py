"""CUDA playback and locked comparisons against all original four-panel release waveforms."""
from pathlib import Path
import torch
from torch.nn import functional as F

from . import advantage_remix as model, advantage_remix_metrics as metrics
from . import advantage_remix_data as data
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
    # Evaluate both margins independently, without sharing the model geometry.
    dry = x.reshape(2,128,512).square().sum((0,2))
    a,b = values[0]
    weakest = torch.stack((a,b,dry-a,dry-b),dim=0).amin(0)
    level = weakest/dry.clamp_min(1.e-18)
    u = ((64.*level-1.)/7.).clamp(0.,1.)
    fraction = 3.*u.square()-2.*u.pow(3)
    factors = torch.stack((torch.ones_like(u),1.+.40*fraction,1.+.20*fraction)).square()
    cap = values[:1]*factors[:,None]
    ratio = (values[1:]+1.e-24)/(cap+1.e-24)
    peaks = ratio.amax(dim=(2,3)).tolist()
    tolerance = 10.**(.0051/10.)
    if not (torch.isfinite(ratio).all() and (ratio<=tolerance).all()):
        raise ArithmeticError("Realized foreground distances exceeded the registered tolerance")
    output = dict(zip(model.ARMS,peaks,strict=True))
    if not activity:
        return output
    grew = (values[1:]+1.e-24)>tolerance*(values[:1]+1.e-24)
    opened = u>0.
    counts = torch.stack((opened,u>=1.,grew[1,0],grew[1,1],grew[2,0],grew[2,1]),dim=-1).sum(1)
    if grew[0].any() or (grew&~opened).any():
        raise ArithmeticError("Growth without an allowance")
    return output,counts.tolist()


@torch.no_grad()
def proposal_errors(net,dry,raw,truth,start):
    """Compare five positions on the same proposal for analysis after scoring.

    Each row reports strict, half, full, learned and best per-block stereo
    foreground error. The best position uses the reference after playback.
    """
    if (tuple(raw)!=metrics.METHODS or net.arm!="joint" or type(start) is not int or start<0
            or start%model.STEP or dry.shape!=(1,2,start+data.SAMPLES) or dry.dtype!=torch.float32
            or truth.shape!=(1,4,2,dry.size(-1)) or truth.dtype!=dry.dtype or truth.device!=dry.device):
        raise ValueError("A complete passage and its learned decision are required")
    wave,estimates = (F.pad(v,(0,model.DELAY)) for v in (dry,raw["release"]))
    audio,_,messages = net.calculate(wave,estimates,net.initial(1),training=True)
    if not torch.equal(audio[...,model.DELAY:],raw["joint"]):
        raise ArithmeticError("Decision inspection changed playback")
    rows = messages[0,:,(start+model.DELAY)//model.STEP:].double()
    if rows.shape!=(3,128,2050) or not torch.isfinite(rows).all():
        raise ArithmeticError("Incomplete decision evidence")
    first,step,_,logits = rows.split((1024,1024,1,1),dim=-1)
    def slices(t):
        return t[0,:3,:,start:].double().reshape(3,2,128,512).transpose(1,2).flatten(-2)
    target = slices(truth)
    actual = slices(raw["joint"])
    residual = first-target
    amount = step.square().sum(-1,keepdim=True)
    best = (-(residual*step).sum(-1,keepdim=True)/amount.clamp_min(1.e-30)).clamp(0.,1.)
    def error(v):
        return v.square().sum((1,2))
    powers = torch.stack([error(v) for v in (residual,residual+.5*step,residual+step,
                                             actual-target,residual+best*step)],dim=-1)
    if (not torch.isfinite(powers).all()
            or (powers[:,4]>powers[:,:3].amin(1)*(1.+1.e-9)+1.e-15).any()):
        raise ArithmeticError("Incorrect best-position estimate")
    relevant = amount>1.e-18
    def sum_active(v):
        return (v*relevant).sum((1,2))
    aggregates = torch.stack((relevant.sum((1,2)),sum_active(torch.sigmoid(logits)),sum_active(best)),dim=-1)
    return torch.cat((powers,aggregates),-1).tolist()


@torch.no_grad()
def measure(p,peers,adapters,x,target,start,audit,*,vocal_levels=None):
    require_cuda(p)
    wave,truth = x.to(DEV),target.to(DEV)
    raw = render(p,peers,adapters,wave,audit)
    measurements = reference.measured(wave,truth,raw,start)
    ratios,usage = distance_check(raw,wave,start,activity=True)
    measurements["maximum_ratios"],measurements["decision_activity"] = ratios,usage
    measurements["rhythm_energy"],measurements["mixed_energy"] = fader_evidence(raw,truth,start)
    # Singles explicitly set this flag. Deck transitions omit the flag.
    if vocal_levels is None or vocal_levels is True:
        measurements["moving_energy"] = moving_evidence(raw,truth,start)
        measurements["proposal_errors"] = proposal_errors(adapters["joint"],wave,raw,truth,start)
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
    if len(files)!=319 or len(repeat)!=8 or sha(out/"endpoint.json")!=endpoint:
        raise ArithmeticError("Incomplete scoring or changed endpoint")
    require_cuda(p)
    save(out/"result.json",dict(plan_sha256=h,endpoint_sha256=endpoint,files=files,repeats=repeat,
          outcomes=result,optimizer_updates=p["optimizer_updates"],repeated_updates=p["repeated_updates"],
          physical_inputs=5110,transition_inputs=424,replayed_inputs=104,artists=213,artist_pairs=106,
          previous_measurements=5110,full_stream_checks=40,device="cuda:0",exact_residual=True,host_qualified=False,
          file_playback=True,zero_flush_samples=model.DELAY,live_input=False,
          mixed_energy_order=list(metrics.MOVE_ORDER),distance_comparisons=5110*128*3*6,
          activity_order=metrics.RULE['decision_audit'],activity_blocks=5110*128*3,
          interval_products=(426+424)*4*8*8,interval_samples=8192,
          interval_views=["natural","fade","cut"],proposal_rows=(426+424)*3,
          proposal_order=metrics.RULE["proposal_order"]))
    print("Completed file comparison",sha(out/"result.json"),result["screen"],result["commercial"],flush=True)
