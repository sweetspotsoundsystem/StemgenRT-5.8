"""CUDA playback and locked comparisons against all original four-panel release waveforms."""
from pathlib import Path
import torch
from torch.nn import functional as F

from . import band_state_remix as model, band_state_remix_metrics as metrics
from . import band_state_remix_data as data
from . import protected_drums_evaluation as study
from . import specialist_exchange_stream as stream, specialist_exchange_evaluation as reference
from .peer_readout_training import read,save,sha

DEV, H, require_cuda = data.DEVICE,model.H,data.require_cuda


ROUTES = ("equal","flat_cross","drop_cross")


def replay_messages(tokens,probabilities,mode):
    """Alter only the messages in a frozen forward pass. Keep the residual path."""
    if mode not in ROUTES:
        raise ValueError("Unknown attention replay mode")
    if (tokens.shape[-2:]!=(model.STEMS,model.TOKEN)
            or probabilities.shape!=(*tokens.shape[:-1],model.STEMS+1)):
        raise ValueError("Expected four tokens and five probabilities per receiver")
    weights = probabilities[...,:model.STEMS]
    if mode=="equal":
        # Four equally weighted messages plus the existing zero-valued option.
        weights = torch.full_like(weights,1./(model.STEMS+1))
    else:
        diagonal = torch.eye(model.STEMS,dtype=torch.bool,device=tokens.device)
        # Keep each receiver's self term. Either reallocate all cross-source
        # mass equally among the three other estimates or send it to zero.
        other = torch.where(diagonal,0.,weights).sum(-1,keepdim=True)
        weights = torch.where(diagonal,weights,other/(model.STEMS-1) if mode=="flat_cross" else 0.)
    values = torch.tanh(tokens[...,2*model.KEY:])
    return values+torch.matmul(weights,values)


class RoutingProbe(model.BandStateRemix):
    """Run a fixed-weight intervention. This is separate from the trained rotated control."""
    def __init__(self,trained,mode):
        if mode not in ROUTES or trained.training or any(t.requires_grad for t in trained.parameters()):
            raise ValueError("Expected a frozen Joint adapter and a replay mode")
        model.inspect_adapter(trained,"joint")
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            super().__init__("joint")
        self.load_state_dict(trained.state_dict(),strict=True)
        self.to(trained.window.device).eval().requires_grad_(False)
        self.mode = mode

    def messages(self,tokens):
        _,probabilities = model.attend(tokens)
        return replay_messages(tokens,probabilities,self.mode)


STATE_PROBES = ("no_local","pooled","rotated","no_drums","no_bass","no_vocals")


class StateProbe(model.BandStateRemix):
    """Change only how a frozen copy of the trained Joint adapter routes local evidence."""
    def __init__(self,trained,mode):
        if (mode not in STATE_PROBES or trained.training
                or any(t.requires_grad for t in trained.parameters())):
            raise ValueError("Expected a frozen Joint adapter and a local state intervention")
        model.inspect_adapter(trained,"joint")
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            super().__init__("joint")
        self.load_state_dict(trained.state_dict(),strict=True)
        self.to(trained.window.device).eval().requires_grad_(False)
        self.mode = mode
        # These maps are nonpersistent buffers. The projections and all
        # other weights keep the learned values, including their hashes.
        for i,name in enumerate(("drums","bass","vocals")):
            route = getattr(self,f"route_{i}")
            if mode=="no_local" or mode=="no_"+name:
                route.zero_()
            elif mode=="pooled":
                route.copy_(route.mean(0,keepdim=True).expand_as(route))
            elif mode=="rotated":
                route.copy_(route.roll(model.BANDS//2,0))


def begin(peers,adapters,batch):
    state = stream.begin(peers,batch)
    return dict(release=state,**{k:(*state,*net.initial(batch)) for k,net in adapters.items()})


def step(peers,adapters,x,states,*,audit=False):
    """Only the incumbent uses the recurrent models. Pass unmodified results to every arm."""
    memory,dry,original,after = model.original(peers,x,states["release"])
    signals,updated = dict(release=original[:,:4].contiguous()),dict(release=after)
    for key,net in adapters.items():
        signal,previous,weights = net(dry,original,*states[key][13:],memory)
        signals[key] = signal
        updated[key] = (*after,previous,weights)
    if audit:
        reference._audit_step(peers,adapters,x,states,signals,updated,playback=model.render)
    return signals,updated


@torch.no_grad()
def render(p,peers,adapters,dry,audit):
    require_cuda(p)
    if (tuple(adapters)!=model.ARMS or dry.device!=DEV or dry.dtype!=torch.float32
            or dry.shape not in ((1,2,data.LENGTH),(1,2,data.SAMPLES))):
        raise ValueError("Expected the three live models and the registered physical CUDA passage")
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


def check_bounds(raw,dry):
    """Check each completed stereo hop against the simultaneous solo and mute limits."""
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
    worst = []
    for k in model.ARMS:
        alt = measured(raw[k])
        limit = baseline.new_tensor([model.specification(k)["max_power_ratio"],1.])
        if not torch.all(alt<=baseline*limit*10.**(.025/10.)+1.e-30):
            raise ArithmeticError("A foreground exceeded a per-hop allowance")
        worst.append((alt/baseline.clamp_min(1.e-30)).amax((0,1)).flatten().tolist())
    return dict(hops=int(dry.size(-1)//H),worst=worst)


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
    measurements["hop_bounds"] = check_bounds(raw,wave)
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
    print("Completed live stem attention comparison",sha(out/"result.json"),result["screen"],result["commercial"],flush=True)
