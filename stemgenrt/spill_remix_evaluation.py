"""CUDA playback and locked comparisons against all original four-panel release waveforms."""
from pathlib import Path
import torch
from torch.nn import functional as F

from . import spill_remix as model, spill_remix_metrics as metrics
from . import spill_remix_data as data
from . import protected_drums_evaluation as study, spill_targets
from . import specialist_exchange_stream as stream, specialist_exchange_evaluation as reference
from .peer_readout_training import read,save,sha

DEV, H, require_cuda = data.DEVICE,model.H,data.require_cuda


def begin(peers,adapters,batch):
    state = stream.begin(peers,batch)
    return dict(release=state,**{k:(*state,*net.initial(batch)) for k,net in adapters.items()})


def step(peers,adapters,x,states,*,audit=False,messages=None):
    """Only the incumbent uses the recurrent models. Pass unmodified results to every arm."""
    bands,dry,original,after = model.original(peers,x,states["release"])
    signals,updated = dict(release=original),dict(release=after)
    for key,net in adapters.items():
        if messages is None:
            signal,previous,weights = model.mix(net,bands,dry,original,*states[key][13:])
        else:
            current,reports = net.exchange(bands,dry,original)
            messages[key].append(data.stack_reports(reports))
            past,prior = states[key][13:]
            signal = model.apply_filters(dry,original,past,torch.cat((prior,current),dim=1),net.window)
            previous,weights = original[...,-H:].contiguous(),current[:,-1:].contiguous()
        signals[key] = signal
        updated[key] = (*after,previous,weights)
    if audit:
        reference._audit_step(peers,adapters,x,states,signals,updated,playback=model.render)
    return signals,updated


@torch.no_grad()
def render(p,peers,adapters,dry,audit,*,messages=None):
    require_cuda(p)
    if (tuple(adapters)!=model.ARMS or dry.device!=DEV or dry.dtype!=torch.float32
            or dry.shape not in ((1,2,data.LENGTH),(1,2,data.SAMPLES))):
        raise ValueError("Expected the three matched filters and the registered physical CUDA passage")
    states = begin(peers,adapters,1)
    chunks = {k:[] for k in metrics.METHODS}
    for x in F.pad(dry,(0,H)).split(data.base.BLOCK,-1):
        require_cuda(p)
        signals,states = step(peers,adapters,x,states,audit=audit,messages=messages)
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


def report_errors(original,truth,dry,start,messages):
    """Assess the six predicted reports over complete, scored two-hop supports."""
    if (start<0 or start%H or dry.size(-1)-start<3*H or original.size(0)!=1 or tuple(messages)!=model.ARMS):
        raise ValueError("Expected one aligned scored passage and all three message streams")
    target = spill_targets.labels(original[...,start:],truth[...,start:],dry[...,start:])
    length = dry.size(-1)//H
    def powers(t):
        return t.double().square().sum((0,1,4)).flatten().tolist()
    ref = target.double()
    details = {}
    for k,blocks in messages.items():
        out = torch.cat(blocks,dim=1)
        if (out.shape!=(1,length+1,3,2,model.MESSAGE) or out.device!=target.device
                or out.dtype!=target.dtype or not torch.all(out.abs()<=1.)):
            raise ArithmeticError("Incomplete or invalid predictions")
        # One delayed prefix and one left boundary before the first supervised hop.
        y = out[:,start//H+2:-1].double()
        details[k] = dict(predicted=powers(y),error=powers(y-ref))
    return dict(hops=target.size(1),target=powers(ref),arms=details)


@torch.no_grad()
def measure(p,peers,adapters,x,target,start,audit,*,vocal_levels=False):
    require_cuda(p)
    wave,truth = x.to(DEV),target.to(DEV)
    reports = {k:[] for k in model.ARMS} if vocal_levels else None
    raw = render(p,peers,adapters,wave,audit,messages=reports)
    measurements = reference.measured(wave,truth,raw,start)
    if vocal_levels:
        require_cuda(p)
        measurements["spill_reports"] = report_errors(raw["release"],truth,wave,start,reports)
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
    print("Completed spill comparison",sha(out/"result.json"),result["screen"],result["commercial"],flush=True)
