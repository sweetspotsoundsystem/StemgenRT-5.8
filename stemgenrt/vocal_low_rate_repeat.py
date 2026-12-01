"""Reconstruct and compare low-rate vocal specialists trained on disjoint crop streams."""
import argparse
import re
from pathlib import Path

import numpy as np
import torch

from . import checkpoint, vocal_continuation_training as scoring
from .banded import BandSeparator
from .bass_agreement import load_gate
from .bass_coherence_training import load_streams
from .filtered_bass import FilteredBassSeparator
from .joint_residual_training import check_track
from .joint_teacher_training import configure
from .peer_readout_training import allowed, read, record_lock, save, sha

SCHEMA = "two-stream-low-rate-vocals-v1"
ARMS = ("original", "repeat")


def load_endpoints(parent, refs):
    if type(parent) is not BandSeparator or parent.sources != ("vocals",) or set(refs) != set(ARMS):
        raise ValueError("Supply the released vocal model and both complete continuations")
    base = checkpoint.state_sha256(parent.state_dict())
    common, models, identities = None, {}, {}
    for arm in ARMS:
        ref = refs[arm]
        if not isinstance(ref["sha256"], str) or not re.fullmatch("[0-9a-f]{64}", ref["sha256"]):
            raise ValueError("A training checkpoint SHA-256 is required")
        state = checkpoint.load_training_checkpoint(ref["path"], sha256=ref["sha256"], device="cpu", restore_rng=False)
        cfg = state.config
        identity = ({k:v for k,v in cfg.items() if k != "data_start"},state.data_identity,state.ema.decay)
        if common is not None and identity != common:
            raise ValueError("The vocal continuations differ in their training recipe or manifest")
        common = identity
        begin = cfg["data_start"]
        if (type(begin) is not int or begin < 0 or begin % 16 or cfg["precision"] != "fp32" or cfg["target_source"] != "vocals"
                or cfg["lr"] != 3e-5 or cfg["min_lr"] != 3e-6 or cfg.get("auxiliary_weight", .1) != .1
                or cfg["steps"] != state.step or state.step != 8000 or cfg["batch_size"] != 16 or state.ema.decay != .995
                or state.ema.updates != state.step or state.ema.base_state_sha256 != base
                or state.model.architecture_metadata != parent.architecture_metadata
                or state.model.provenance["parent_training_updates"] != parent.provenance["training_updates"]
                or state.next_sample_index != begin + state.step*cfg["batch_size"]):
            raise ValueError("Incomplete or incompatible low-rate vocal training endpoint")
        model = state.ema.inference_copy(state.model).eval().requires_grad_(False)
        fixed = dict(model.named_buffers())
        if fixed.keys() != dict(parent.named_buffers()).keys() or any(not torch.equal(fixed[k], v.cpu()) for k,v in parent.named_buffers()):
            raise ValueError("Vocal training changed a fixed inference buffer")
        models[arm] = model
        identities[arm] = {"checkpoint_sha256":ref["sha256"],"state_sha256":checkpoint.state_sha256(model.state_dict()),
                           "parent_state_sha256":base,"updates":state.step,"data_range":[begin,state.next_sample_index]}
    ranges = sorted(v["data_range"] for v in identities.values())
    if ranges[0][1] > ranges[1][0]:
        raise ValueError("The independent vocal continuations require disjoint crop addresses")
    return models, identities


def systems_for(p, seal, device):
    release, bass, tracks = load_streams(p, "cpu")
    vocal = release["vocals"]
    siblings, identities = load_endpoints(vocal, {"original":p["original_vocal"], "repeat":seal["checkpoint"]})
    if identities != seal["endpoints"]:
        raise ValueError("Vocal states differ from the sealed training endpoint")
    filt = p["filter"]
    gate = load_gate(filt["path"],filt["sha256"],"conditional",p["child_state_sha256"])
    filtered = FilteredBassSeparator(bass,gate).eval().requires_grad_(False)
    return tracks,release["bass"].to(device),release["drums"].to(device),filtered.to(device),{k:v.to(device) for k,v in {"filtered":vocal,**siblings}.items()}


def collect(p, digest, output, device, panel, indices=None):
    endpoint=read(output/"endpoint.json")
    if endpoint["plan_sha256"] != digest or sha(endpoint["checkpoint"]["path"]) != endpoint["checkpoint"]["sha256"]:
        raise ValueError("Require completed, authenticated vocal endpoints")
    systems=systems_for(p,endpoint,device)
    folder=output/panel/device
    folder.mkdir(exist_ok=True,parents=True)
    seen=set()
    for i,item in enumerate(p[panel]):
        if indices is not None and i not in indices:continue
        allowed(p);f=folder/f"{i:03d}.json"
        key=dict(item,device=device,plan_sha256=digest,endpoint_sha256=sha(output/"endpoint.json"))
        with record_lock(f.with_suffix(".lock")):
            if f.exists():
                row=read(f)
                if any(row.get(k)!=v for k,v in key.items()):raise ValueError("Saved artist identity changed")
            else:
                track=systems[0][item["id"]]
                check_track(track,item)
                save(f,key|scoring.measure(p,track,item,systems,seen,device))
        print(device,panel,i+1,item["name"],flush=True)


def report(p, digest, output, device):
    endpoint=sha(output/"endpoint.json"); panels={};files={}
    for panel in ("replication","primary"):
        rows=[]
        for i,item in enumerate(p[panel]):
            f=output/panel/device/f"{i:03d}.json";row=read(f)
            if row["plan_sha256"]!=digest or row["device"]!=device or row["endpoint_sha256"]!=endpoint or any(row.get(k)!=v for k,v in item.items()):
                raise ValueError("An artist observation differs from the registered endpoint or panel")
            files[panel+"/"+f.name]=sha(f)
            if min(row["active"])>0:rows.append(row)
        groups={k:np.flatnonzero([r["root"]==k for r in rows]) for k in sorted({r["root"] for r in p[panel]})}
        checks={"coverage":len(groups)==2 and all(len(v)>=8 for v in groups.values())};effects={}
        if len(groups)==2 and all(len(ix) for ix in groups.values()):
            rng=np.random.default_rng(p["seed"])
            draws=np.concatenate([rng.choice(ix,(20000,len(ix))) for ix in groups.values()],axis=1)
            for arm,base in (("original","filtered"),("repeat","filtered"),("repeat","original"),("repeat","release")):
                v=np.stack([scoring.delta(row,arm,base) for row in rows])
                fields=np.c_[v[:,:2],v[:,:2].mean(1)]
                effects[arm+"_minus_"+base]={"mean_db":v.mean(0).tolist(),"joint_mean_db":float(fields[:,2].mean()),
                    "intervals_vocals_other_joint":np.percentile(fields[draws].mean(1),[2.5,97.5],axis=0).tolist(),
                    "per_corpus":{k:v[ix].mean(0).tolist() for k,ix in groups.items()}}
            first=effects["original_minus_filtered"]["mean_db"];rep=effects["repeat_minus_filtered"];m=rep["mean_db"]
            checks.update(original_positive=min(first[:2])>0,repeat_positive=min(m[:2])>0,
                          quiet=m[2]>=-.05,isolated=m[3]>=-.10,absent=m[4]<=.25,bass_exact=all(x==0 for x in m[5:7]),
                          boundary_high=max(m[7:])<=.10)
            if panel=="primary":
                lo=rep["intervals_vocals_other_joint"][0]
                checks.update(vocals=m[0]>=.04,other=m[1]>=.03,paired_lower=lo[1]>0 and lo[2]>0,
                              corpora=all(sum(v[:2])>0 for v in rep["per_corpus"].values()))
        panels[panel]={"scoreable":len(rows),"counts":{k:len(ix) for k,ix in groups.items()},"checks":checks,"effects":effects}
    result={"plan_sha256":digest,"endpoint_sha256":endpoint,"device":device,"metrics":scoring.METRICS,"panels":panels,"artist_files":files,
            "eligible_for_development":all(all(r["checks"].values()) for r in panels.values())}
    save(output/("result-"+device+".json"),result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("score","report"));parser.add_argument("--plan",type=Path,required=True)
    parser.add_argument("--sha256",required=True);parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args=parser.parse_args();p=read(args.plan)
    if (sha(args.plan)!=args.sha256 or p["schema"]!=SCHEMA or any(sha(f)!=h for f,h in (p["source_bindings"]|p["input_bindings"]).items())
            or {r["artist"] for r in p["primary"]}&{r["artist"] for r in p["replication"]}):
        raise ValueError("Unknown vocal replication protocol")
    allowed(p)
    configure(p["seed"],args.device if args.stage=="score" else "cpu")
    if args.stage=="report":report(p,args.sha256,args.output,args.device)
    else:
        for panel in ("replication","primary"):collect(p,args.sha256,args.output,args.device,panel)
