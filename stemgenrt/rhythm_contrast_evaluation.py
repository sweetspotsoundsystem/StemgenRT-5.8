"""Verify four-panel CUDA playback against the release and the frozen adaptive filters."""
from pathlib import Path
import torch
from torch.nn import functional as F

from . import rhythm_contrast as model, rhythm_contrast_metrics as metrics
from . import rhythm_contrast_data as data
from . import protected_drums_evaluation as study
from . import specialist_exchange_stream as stream, specialist_exchange_evaluation as reference
from .adaptive_remix_evaluation import check_previous
from . import deck_faders
from .peer_readout_training import read,save,sha

DEV, H, require_cuda = data.DEVICE,model.H,data.require_cuda


def begin(peers,adapters,batch):
    state = stream.begin(peers,batch)
    return dict(release=state,**{k:(*state,*net.initial(batch)) for k,net in adapters.items()})


def step(peers,adapters,x,states,*,audit=False):
    """Share both frozen stages. Each transfer supplies its own independent overlap."""
    shared=adapters["joint"]
    if any(adapter.filters is not shared.filters for adapter in adapters.values()):
        raise ValueError("All branches need the same frozen filters")
    bands,dry,raw,after,rows=model.original(peers,x,states["release"],shared.head.partials)
    prior,last,weights=model.parent.mix(shared.filters,bands,dry,raw,*states["joint"][13:15])
    signals,updated=dict(release=raw),dict(release=after)
    for key,net in adapters.items():
        delta,tail=model.overlap(net.head(rows),states[key][15],peers[model.SOURCES[0]].synthesis)
        signals[key]=model.transfer(dry,prior,delta)
        updated[key]=(*after,last,weights,tail)
    if audit:
        reference._audit_step(peers,adapters,x,states,signals,updated,playback=model.render)
        a,b=model.parent.render(peers,shared.filters,x,states["joint"][:15])
        if not torch.equal(a,prior) or any(not torch.equal(i,j) for i,j in zip(b,updated["joint"][:15],strict=True)):
            raise ArithmeticError("Sharing the frozen filter stage changed a waveform or state")
    return signals,updated,prior


@torch.no_grad()
def render(p,peers,adapters,dry,audit):
    require_cuda(p)
    if (tuple(adapters)!=model.ARMS or dry.device!=DEV or dry.dtype!=torch.float32
            or dry.shape not in ((1,2,data.LENGTH),(1,2,data.SAMPLES))):
        raise ValueError("Expected three paired corrections and the registered physical CUDA passage")
    states = begin(peers,adapters,1)
    chunks = {k:[] for k in (*metrics.METHODS,"filters")}
    for x in F.pad(dry,(0,H)).split(data.base.BLOCK,-1):
        require_cuda(p)
        signals,states,prior = step(peers,adapters,x,states,audit=audit)
        chunks["filters"].append(prior)
        for k,signal in signals.items():
            chunks[k].append(signal)
    result = {k:torch.cat(parts,-1)[...,H:] for k,parts in chunks.items()}
    for y in result.values():
        if (y.shape!=(1,4,2,dry.size(-1)) or not torch.isfinite(y).all()
                or not torch.equal(y[:,3],dry-((y[:,0]+y[:,1])+y[:,2]))):
            raise ArithmeticError("Wrong waveform or residual")
    if any(not torch.isfinite(v).all() for s in states.values() for v in s):
        raise ArithmeticError("Nonfinite filter or model state")
    prior = result.pop("filters")
    return result,prior


def grouped(raw,truth,start):
    """Validate every group sum against a second GPU calculation, then retain the four extras."""
    if (tuple(raw)!=metrics.METHODS or type(start) is not int or start<0
            or truth.shape!=(1,4,2,start+data.SAMPLES) or truth.dtype!=torch.float32 or truth.requires_grad
            or any(v.shape!=truth.shape or v.requires_grad or v.dtype!=truth.dtype
                   or v.device!=truth.device for v in raw.values())):
        raise ValueError("Expected aligned estimates for all four methods")
    error = torch.cat([v[:,:3,:,start:].double()-truth[:,:3,:,start:].double() for v in raw.values()])
    vectors = error.new_tensor([[float(j in group) for j in range(3)] for group in deck_faders.MOVES])
    result = {}
    for key,n in (("whole",data.SAMPLES),("first",deck_faders.OPENING)):
        direct,cov = deck_faders.error_energies(error[...,:n])
        combined = ((vectors@cov)*vectors).sum(2)
        # Near cancellation the allowance scales with total individual error.
        limit = 2.e-10*direct[:,:3].sum(1,keepdim=True)+1.e-12
        if not (torch.isfinite(combined).all() and ((combined-direct).abs()<=limit).all()):
            raise ArithmeticError("Grouped and individual fader measurements disagree")
        result[key] = dict(zip(raw,direct[:,3:].tolist(),strict=True))
    return result


def rhythm(raw,prior,truth,start):
    """Check paired transfers on the individual samples before saving their energy sums."""
    if (tuple(raw)!=metrics.METHODS or type(start) is not int or start<0
            or truth.ndim!=4 or truth.shape[:3]!=(1,4,2) or start>=truth.size(-1)
            or any(v.shape!=truth.shape or v.requires_grad or v.dtype!=torch.float32 or v.device!=truth.device
                   for v in (truth,prior,*raw.values()))):
        raise ValueError("Expected aligned four-stem estimates")
    before=prior[0,:2].double()
    reference=truth[0,:2,:,start:].double()
    stats,peaks={},{}
    for k,y in (("filters",prior),*((s,raw[s]) for s in model.ARMS)):
        pair=y[0,:2].double()
        drift=(pair-before).sum(0).abs()
        allowance=torch.finfo(torch.float32).eps*pair.abs().sum(0)+1.e-35
        if (not torch.isfinite(y).all() or not torch.equal(y[:,2],prior[:,2])
                or not (drift<=allowance).all()):
            raise ArithmeticError("A transfer changed Vocals or the combined rhythm beyond rounding")
        d,b=pair[...,start:]-reference
        stats[k]=[float(v) for v in (.5*(d-b).square().sum(),d.square().sum(),b.square().sum(),
                                        (d+b).square().sum())]
        peaks[k]=float(drift.max())
    return stats,peaks


@torch.no_grad()
def measure(p,peers,adapters,x,target,start,audit,*,vocal_levels=False):
    require_cuda(p)
    wave,truth=x.to(DEV),target.to(DEV)
    raw,prior=render(p,peers,adapters,wave,audit)
    measurements=reference.measured(wave,truth,raw,start)
    measurements["fader"]=grouped(raw,truth,start)
    measurements["rhythm"],measurements["rounding"]=rhythm(raw,prior,truth,start)
    measurements["filter_output"]=data.base.digest([prior[...,start:]])
    if vocal_levels:
        measurements["vocal_energy"]={k:float(y[0,2,:,start:].contiguous().double().square().sum())
                                       for k,y in raw.items()}
    return measurements


def check_filters(p,folder,result,record,relative):
    key=relative+".gz"
    path=folder/key
    if sha(path)!=result["files"][key] or p["input_bindings"].get(str(path))!=sha(path):
        raise ValueError("Archived filter result changed")
    previous=study.compressed(path)
    if (previous["plan_sha256"]!=p["filters"]["plan"]["sha256"]
            or previous["endpoint_sha256"]!=p["filters"]["endpoint"]["sha256"]):
        raise ValueError("Incorrect frozen filters")
    study.compare(record,previous,("release",))
    for fresh,old in zip(record["cuts"],previous["cuts"],strict=True):
        for tag,a in fresh.items():
            b=old[tag]
            if a["filter_output"]!=b["outputs"]["joint"]:
                raise ArithmeticError("Frozen filter waveform changed")
            for arm in model.ARMS:
                if any(abs(a[span]["error"][arm][2]-b[span]["error"]["joint"][2])>
                       2.e-10*b[span]["error"]["joint"][2]+1.e-12 for span in ("first","whole")):
                    raise ArithmeticError("Vocal error changed")
                energy=a["whole"]["error"][arm][:2]
                if any(abs(x-y)>2.e-10*max(x,y)+1.e-12 for x,y in zip(a["rhythm"][arm][1:3],energy,strict=True)):
                    raise ArithmeticError("The transfer measurements do not match")
            x,y=a["rhythm"]["filters"][1:3],b["whole"]["error"]["joint"][:2]
            if any(abs(r-s)>2.e-10*max(r,s)+1.e-12 for r,s in zip(x,y,strict=True)):
                raise ArithmeticError("Parent energy changed")


def score(p,h,out,peers,adapters):
    require_cuda(p)
    if (out/"result.json").exists():
        raise ValueError("Evaluation has already finished")
    endpoint = sha(out/"endpoint.json")
    prior = read(p["frozen_result"]["path"])
    if sha(p["frozen_result"]["path"])!=p["frozen_result"]["sha256"]:
        raise ValueError("Changed comparison")
    frozen,_,old=data.parent_info(p)
    data.verify_filters(p,adapters["joint"].filters)
    def verify(record,relative,pair):
        check_previous(p,prior,record,relative)
        check_filters(p,frozen,old,record,relative)
    groups,duos,files,repeat = study.paired_rows(p,h,out,peers,adapters,metadata=dict(endpoint_sha256=endpoint),
                                                 check=verify,measure=measure)
    data.verify_parents(peers)
    data.verify_filters(p,adapters["joint"].filters)
    require_cuda(p)
    result = metrics.report(groups,duos)
    comparison = {}
    folder = Path(p["frozen_result"]["path"]).parent
    for panel,rows in groups.items():
        previous = []
        for i,row in enumerate(rows):
            key = f"{panel}/{i:03}.json.gz"
            saved = folder/key
            if sha(saved)!=prior["files"][key] or prior["files"][key]!=p["input_bindings"][str(saved)]:
                raise ValueError("Changed mask study measurements")
            previous.append(study.compressed(saved))
        comparison[panel] = metrics.previous_masks(panel,rows,previous)
    if len(files)!=319 or len(repeat)!=8 or sha(out/"endpoint.json")!=endpoint:
        raise ArithmeticError("Incomplete scoring or changed endpoint")
    require_cuda(p)
    save(out/"result.json",dict(plan_sha256=h,endpoint_sha256=endpoint,files=files,repeats=repeat,
          transfer=metrics.transfer_report(groups,duos),frozen_measurements=5110,
          outcomes=result,mixer=metrics.mixer_report(groups,duos),previous_joint=comparison,optimizer_updates=p["optimizer_updates"],repeated_updates=p["repeated_updates"],
          physical_inputs=5110,transition_inputs=424,replayed_inputs=104,artists=213,artist_pairs=106,
          previous_measurements=5110,full_stream_checks=40,device="cuda:0",exact_residual=True,host_qualified=False))
    print("Completed paired transfer comparison",sha(out/"result.json"),result["screen"],result["commercial"],flush=True)
