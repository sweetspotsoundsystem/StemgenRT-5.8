"""Replay the frozen filters on identical registered excerpts and retain one synthesis overlap."""
from functools import partial
from pathlib import Path
import torch
from torch.nn import functional as F

from . import adaptive_remix_data as prior, adaptive_remix_training as filters
from . import mask_competition_data as shards, rhythm_contrast as model
from . import specialist_exchange_data as base, specialist_exchange_stream as stream
from . import checkpoint
from .peer_readout_training import read,sha

SEED = 2026121455
H,K = model.H,model.K
DEVICE,RELEASE = base.DEVICE,base.RELEASE
WARM,SAMPLES,LENGTH = base.WARM,base.SAMPLES,base.LENGTH
SHARDS,BATCHES,PER_SHARD = shards.SHARDS,shards.BATCHES,shards.PER_SHARD
require_cuda,verify_parents,load_peers = base.require_cuda,base.verify_parents,base.load_peers
protocol,catalogue = prior.protocol,prior.catalogue


def parent_info(p):
    """A filter plan, its final moving average and all its waveform evidence belong together."""
    info=p["filters"]
    if set(info)!={"plan","endpoint","result","ema"}:
        raise ValueError("Expected a frozen filter plan, endpoint, EMA and result")
    folder=Path(info["plan"]["path"]).parent/"records"
    for key,file in (("plan",folder.parent/"experiment-plan.json"),
                     ("endpoint",folder/"endpoint.json"),("result",folder/"result.json")):
        rec=info[key]
        if (rec["path"]!=str(file) or not file.is_absolute() or file.resolve()!=file
                or rec["sha256"]!=p["input_bindings"].get(str(file)) or sha(file)!=rec["sha256"]):
            raise ValueError("Unbound filter evidence")
    plan=read(info["plan"]["path"])
    result=read(folder/"result.json")
    end=read(folder/"endpoint.json")
    digest=info["plan"]["sha256"]
    state=folder/"recovery.pt"
    if (plan["schema"]!=model.parent.SCHEMA or plan["training"]!=filters.TRAINING
            or plan["parent_hashes"]!=p["parent_hashes"] or plan["models"]!=p["models"]
            or end["plan_sha256"]!=digest or end["ema"]["joint"]!=info["ema"]
            or end["parents"]!=RELEASE or result["endpoint_sha256"]!=info["endpoint"]["sha256"]
            or result["plan_sha256"]!=digest or result["physical_inputs"]!=5110 or not result["exact_residual"]
            or len(result["files"])!=319 or not state.is_file() or state.resolve()!=state
            or p["input_bindings"].get(str(state))!=end["recovery_sha256"] or sha(state)!=end["recovery_sha256"]):
        raise ValueError("Filter and checkpoint belong to different studies")
    return folder,plan,result


def validate(p):
    prior.validate(p)
    folder,plan,result=parent_info(p)
    if any(p[k]!=plan[k] for k in ("training_runtime","gpu_uuid","allocation","manifest","schedule_source",
                                 "transfer_source","frozen_result","order","schedule","pairs","held","fit_songs")):
        raise ValueError("Changed physical schedule or evaluation set")
    for rel,h in result["files"].items():
        file=folder/rel
        if (file.resolve()!=file or not file.is_relative_to(folder) or not file.name.endswith(".json.gz")
                or p["input_bindings"].get(str(file))!=h):
            raise ValueError("Unbound filter evaluation record")


def load_filters(p,device):
    """Restore the joint filter for inference only. The transfer optimizer has no access to it."""
    folder,_,_=parent_info(p)
    parent=filters.load_adapters(folder,p["filters"]["plan"]["sha256"],device)["joint"]
    verify_filters(p,parent)
    return parent


def verify_filters(p,net):
    model.parent.inspect_adapter(net,"joint")
    if (net.training or any(v.requires_grad for v in net.parameters())
            or checkpoint.state_sha256(net.state_dict())!=p["filters"]["ema"]):
        raise ArithmeticError("The adaptive parent changed")


def _cache(peers,net,dry,truth,start,guard):
    n,b=dry.size(-1),dry.size(0)
    if (dry.shape!=(b,2,n) or truth.shape!=(b,4,2,n) or b<1 or n%H or type(start) is not int
            or start%H or not H<=start<n or any(t.requires_grad or t.dtype!=torch.float32 or t.device!=dry.device
                                                for t in (dry,truth))):
        raise ValueError("Expected warm matched float32 audio and targets")
    indices=model.bank().to(dry.device)
    states=stream.begin(peers,b)
    past,weight=net.initial(b)
    parts=[[] for _ in range(5)]
    filtered=[]
    padded=F.pad(dry,(0,H))
    for left in range(0,n+H,base.BLOCK):
        guard()
        x=padded[...,left:left+base.BLOCK]
        bands,mix,raw,states,inputs=model.original(peers,x,states,indices)
        prior,past,weight=model.parent.mix(net,bands,mix,raw,past,weight)
        # Here offset zero emits left-H. Keep the previous raw transfer frame and exactly n-start outputs.
        skip=max(0,start-left)
        if skip<mix.size(-1):
            for dest,v in zip(parts,inputs,strict=True):
                dest.append(v[:,skip//H:])
        skip=max(0,start+H-left)
        if skip<mix.size(-1):
            filtered.append(prior[...,skip:])
    rows=[torch.cat(values,dim=1).contiguous() for values in parts]
    rows.append(torch.cat(filtered,dim=-1).contiguous())
    return (*rows,dry[...,start:].contiguous(),truth[...,start:].contiguous())


def check(rows,batch,samples):
    n=samples//H+1
    shapes=[(batch,n,c,w) for c,w in zip(model.VALID,model.WIDTHS,strict=True)]
    shapes.extend(((batch,n,K,2,2),(batch,n,K,4,4),(batch,n),(batch,4,2,samples),
                   (batch,2,samples),(batch,4,2,samples)))
    if (len(rows)!=len(shapes) or batch<=0 or samples<1 or samples%H or any(
            x.shape!=s or x.device!=DEVICE or x.dtype!=torch.float32 or x.requires_grad
            or x.is_inference() or not x.is_contiguous() or not torch.isfinite(x).all()
            for x,s in zip(rows,shapes,strict=True))):
        raise ArithmeticError("Missing or invalid CUDA observations")
    d,b,v,o=rows[5].unbind(1)
    if not torch.equal(o,rows[6]-((d+b)+v)) or rows[4].min()<0 or rows[4].max()>1:
        raise ArithmeticError("Mismatched filter residual or activity")


@torch.no_grad()
def capture(p,peers,dry,truth,*,net):
    require_cuda(p)
    if (torch.is_inference_mode_enabled() or dry.shape!=(2,2,LENGTH) or truth.shape!=(2,4,2,LENGTH)
            or dry.device!=DEVICE or truth.device!=DEVICE or net.window.device!=DEVICE):
        raise ValueError("Two registered complete CUDA examples required")
    rows=_cache(peers,net,dry,truth,WARM,lambda:require_cuda(p))
    check(rows,2,SAMPLES)
    return rows


def prepare(p,peers,shard):
    require_cuda(p)
    net=load_filters(p,DEVICE)
    result=shards.prepare(p,peers,shard,capture_fn=partial(capture,net=net))
    verify_filters(p,net)
    require_cuda(p)
    return result


def predict(peers,rows,adapter=None):
    prior,dry=rows[5:7]
    if adapter is None:
        return prior
    frames=adapter(rows[:5])
    synth=peers[model.SOURCES[0]].synthesis
    window=frames*synth.spectral_window
    delta=(window[:,1:,:,:H]+window[:,:-1,:,H:])/synth.spectral_denominator
    return model.transfer(dry,prior,delta.transpose(1,2).flatten(-2))
