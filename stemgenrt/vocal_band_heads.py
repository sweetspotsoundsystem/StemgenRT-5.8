"""Compose one native residual vocal specialist from verified frequency-band output heads."""
import copy
import itertools

import torch

from . import checkpoint, projected_vocal_expert as projected, vocal_priority_training as priority
from ._model.bands import BAND_EDGES
from .peer_readout_training import read, sha

SCHEMA = "vocal-band-head-selection-v1"
ARMS = ("one_donor","band_donors")
DONORS = ("projected","vocal_only","frozen")
EDGES = (0,16,96,513)


def choices():
    return sorted(itertools.product(range(3), repeat=3), key=lambda x:(sum(a!=b for a,b in zip(x,x[1:])),x))


def name(choice):
    return "bands_"+"".join(map(str,choice))


def sources(p, peers):
    ref=p["priority_source"]
    if sha(ref["plan"])!=ref["plan_sha256"]:
        raise ValueError("Changed vocal-priority source plan")
    old=read(ref["plan"])
    if any(old[k]!=p[k] for k in ("peers","teacher","bounded_control","projected_reference")):
        raise ValueError("The native band donors have different acoustic parents")
    voice=priority.load_donor(old,ref["plan_sha256"],peers,ref["checkpoint"],ref["checkpoint_sha256"],"vocal_only")
    other=priority.previous_donors(old,peers)[priority.PREVIOUS]
    donors=(other,voice,peers["vocals"])
    baseline=peers["vocals"].state_dict()
    for donor in donors:
        state=donor.state_dict()
        if state.keys()!=baseline.keys() or any(not torch.equal(v,baseline[k]) for k,v in state.items() if not k.startswith("backbone.mask_heads.")):
            raise ValueError("A donor differs outside the native band output heads")
    return donors


@torch.no_grad()
def compose(donors, choice):
    if len(donors)!=3 or tuple(choice) not in choices():
        raise ValueError("Select a registered native donor for each frequency range")
    child=copy.deepcopy(donors[2]).eval().requires_grad_(False)
    if child.sources!=("vocals",) or child.backbone.edges!=BAND_EDGES or any(x not in BAND_EDGES for x in EDGES):
        raise ValueError("Unexpected native vocal band geometry")
    for group,(first,last,_) in enumerate(child.backbone.groups):
        target=child.backbone.mask_heads[group]
        for row,band in enumerate(range(first,last)):
            left=child.backbone.edges[band]
            region=int(left>=EDGES[1])+int(left>=EDGES[2])
            source=donors[choice[region]].backbone.mask_heads[group]
            target.weight[row].copy_(source.weight[row])
            target.bias[row].copy_(source.bias[row])
    return child


def load_donor(p, plan_sha, peers, path, digest, arm):
    if p["schema"]!=SCHEMA or arm not in ARMS or sha(path)!=digest:
        raise ValueError("Changed band-head checkpoint, plan or arm")
    st=torch.load(path,map_location="cpu",weights_only=True)
    if (st["schema"]!=SCHEMA or st["plan_sha256"]!=plan_sha or st["device"]!="cuda:0" or st["peers"]!=p["peers"]
            or st["priority_source"]!=p["priority_source"] or st["projected_reference"]!=p["projected_reference"]
            or st["teacher"]!=p["teacher"] or set(st["arms"])!=set(ARMS)
            or {k:checkpoint.state_sha256(v.state_dict()) for k,v in peers.items()}!=p["peers"]):
        raise ValueError("Changed native vocal sources or calibration identity")
    a=st["arms"][arm];chosen=tuple(a["choices"])
    if chosen not in choices() or (arm=="one_donor" and len(set(chosen))!=1):
        raise ValueError("Invalid registered band choices")
    donors=sources(p,peers)
    native=compose(donors,chosen)
    tensors={n:v for n,v in native.named_parameters() if n.startswith("backbone.mask_heads.")}
    stored=a["parameters"]
    if (list(tensors)!=list(stored) or checkpoint.state_sha256(stored)!=a["sha256"]
            or not all(torch.equal(v.detach().cpu(),stored[n]) for n,v in tensors.items())
            or checkpoint.state_sha256(native.state_dict())!=a["native_sha256"]):
        raise ValueError("Saved band tensors differ from their measured native model")
    native.provenance["vocal_band_heads"]=dict(arm=arm,plan_sha256=plan_sha,checkpoint_sha256=digest,parents=p["peers"],
                                              calibration_artists=len(p["fit"]),donors=[DONORS[i] for i in chosen],
                                              bin_edges=list(EDGES),source_checkpoints=[p["projected_reference"]["checkpoint_sha256"],
                                                                                      p["priority_source"]["checkpoint_sha256"]])
    return native


class BandHeadSession(projected.ProjectedExpertSession):
    origin_key="vocal_band_heads"
    arms=ARMS
    count_key="calibration_artists"
    expected_count=24

    def __init__(self, base, base_info, donor, donor_info, plan_sha, checkpoint_sha, arm, weight):
        meta=donor_info.get("provenance",{}).get(self.origin_key,{})
        names=meta.get("donors",[])
        if (meta.get("bin_edges")!=list(EDGES) or len(names)!=3 or any(k not in DONORS for k in names)
                or arm=="one_donor" and len(set(names))!=1):
            raise ValueError("The selected vocal graph has an invalid band contract")
        super().__init__(base,base_info,donor,donor_info,plan_sha,checkpoint_sha,arm,weight)
