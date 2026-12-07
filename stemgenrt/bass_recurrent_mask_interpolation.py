"""Recombine the actual learned changes to native shared Bass recurrence and complex masks."""
import copy
import itertools
import random
from collections import defaultdict

import torch

from . import checkpoint,shared_bass_training as learned
from .peer_readout_training import read,sha

SCHEMA="bass-recurrent-mask-interpolation-v1"
ARMS=("tied","separate")
GRID=(-1.,-.5,0.,.5,1.)
CONTROL="original_adaptation"


def controls():
    return sorted(itertools.product(GRID,repeat=2),key=lambda v:(sum(abs(x) for x in v),v))


def name(scales):
    return "pair_"+str(GRID.index(scales[0]))+"_"+str(GRID.index(scales[1]))


def passages(old,seed,warm,scored):
    """Sample physical intervals in the gaps left by the registered optimizer excerpts."""
    length=warm+scored;used=defaultdict(list)
    if length%128:raise ValueError("Expected complete calibration hops")
    for r in old["schedule"]:used[r["id"]].append(r["offset"])
    rng=random.Random(seed);corpora=defaultdict(lambda:defaultdict(list))
    for item in sorted(old["fit"],key=lambda v:v["id"]):
        lefts=sorted(used[item["id"]]);taken=old["warmup_samples"]+old["train_scored_samples"]
        starts=[0]+[x+taken for x in lefts]
        for low,high in zip(starts,lefts+[item["frames"]],strict=True):
            available=(high-low)//128;size=length//128
            if available<size:continue
            shift=rng.randrange(available%size+1)*128
            for at in range(low+shift,high-length+1,length):
                corpora[item["root"]][item["artist"]].append({"id":item["id"],"name":item["name"],"root":item["root"],"offset":at})
    output=[]
    for root in sorted(corpora):
        artists=sorted(k for k,v in corpora[root].items() if len(v)>=4);rng.shuffle(artists)
        if len(artists)<12:raise ValueError("Insufficient eligible calibration artists")
        for artist in artists[:12]:
            clips=rng.sample(corpora[root][artist],4)
            output.append(dict(artist=artist,root=root,clips=clips))
    if len(output)!=24:raise ValueError("Expected two calibration corpora")
    return output


def source(p,peers):
    ref=p["adapted_bass"]
    if sha(ref["plan"])!=ref["plan_sha256"]:raise ValueError("Changed source Bass plan")
    old=read(ref["plan"])
    if any(old[k]!=p[k] for k in ("peers","teacher")):raise ValueError("The adapted parents differ")
    return learned.load_deployed(old,ref["plan_sha256"],peers,ref["checkpoint"],ref["checkpoint_sha256"],"deployed_objective")


@torch.no_grad()
def mix_tensor(base,adapted,scale):
    if scale not in GRID or base.shape!=adapted.shape or base.dtype!=torch.float32 or base.device!=adapted.device or adapted.dtype!=base.dtype:
        raise ValueError("Unexpected native scaling coefficient or tensor")
    if scale==0:return base
    if scale==1:return adapted
    return (base.double()+scale*(adapted.double()-base.double())).float()


@torch.no_grad()
def blend(peers,donor,scales):
    if next(peers.parameters()).device.type!="cuda":raise RuntimeError("Construct experimental Bass fits on CUDA")
    if tuple(scales) not in controls():raise ValueError("Unregistered native Bass scale pair")
    net=copy.deepcopy(peers["bass"]).eval().requires_grad_(False)
    original=learned.parameters(peers);trained=learned.parameters(donor);target=dict(net.named_parameters())
    for key,w in original.items():
        factor=scales[1] if ".mask_heads." in key else scales[0]
        target[key.removeprefix("bass.")].copy_(mix_tensor(w,trained[key],factor))
    return net


def load_deployed(p,plan_sha,peers,path,digest,arm):
    if sha(path)!=digest or p["schema"]!=SCHEMA or arm not in ARMS:raise ValueError("Changed native blend or arm")
    state=torch.load(path,map_location="cpu",weights_only=True)
    if (state["schema"]!=SCHEMA or state["plan_sha256"]!=plan_sha or state["peers"]!=p["peers"] or state["source"]!=p["adapted_bass"]
            or state["device"]!="cuda:0" or set(state["arms"])!=set(ARMS) or state["teacher"]!=p["teacher"]):
        raise ValueError("Different native Bass blend lineage")
    base={k:checkpoint.state_sha256(v.state_dict()) for k,v in peers.items()}
    if base!=p["peers"]:raise ValueError("Different native peers")
    item=state["arms"][arm];w=item["parameters"]
    if (tuple(item["scales"]) not in controls() or (arm=="tied" and len(set(item["scales"]))!=1)
            or checkpoint.state_sha256(w)!=item["sha256"]):
        raise ValueError("Changed calibrated coefficients or native tensors")
    out=copy.deepcopy(peers).eval().requires_grad_(False)
    from .bass_mask_pilot import apply_heads
    apply_heads(out,w,parameters=learned.parameters)
    out["bass"].base.provenance["recurrent_mask_interpolation"]=dict(plan_sha256=plan_sha,checkpoint_sha256=digest,scales=item["scales"],
                                                                  trained_updates=learned.STEPS,source=p["adapted_bass"])
    return out
