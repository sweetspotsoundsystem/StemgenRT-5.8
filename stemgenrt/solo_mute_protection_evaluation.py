"""Evaluate certified reverse-pass stems on held, physically soloed and muted music."""
import argparse
from collections import defaultdict
import os
from pathlib import Path

import numpy as np
import torch

from . import reverse_context_fusion as fusion,reverse_context_fusion_training as direction,solo_mute_protection as protection
from .joint_teacher_training import configure,runtime
from .peer_readout_training import allowed,read,save,sha
from .reverse_context_fusion_playback import load_weights
from .solo_routing_catalogues import interval

SCHEMA="solo-mute-protected-reverse-v1"
SEED=20261543
START,STOP=direction.START,direction.STOP
ROLES=direction.ROLES
KINDS=("natural",)+tuple(k+"_"+v for k in ROLES for v in ("solo","absent"))
PAIRS=(("protected","released"),("raw","released"),("half","released"),("protected","raw"),("protected","half"))


def waveforms(data):
    truth=torch.stack([data[k] for k in ROLES])
    for kind in KINDS:
        if kind=="natural":
            yield kind,data["mixture"],truth
            continue
        role,mode=kind.split("_");i=ROLES.index(role)
        one=torch.zeros_like(truth);one[i]=truth[i]
        if mode=="solo":yield kind,truth[i],one
        else:yield kind,data["mixture"]-truth[i],truth-one


def evaluate(wave,materials,weights):
    base,extras=fusion.passes(wave.numpy(),materials.render,("reverse",))
    dry=wave.to("cuda");release=torch.from_numpy(base).to("cuda");fourth=torch.from_numpy(extras["reverse"]).to("cuda")
    q=direction.bands(release,fourth,START,STOP)
    raw=direction.estimate(dry,release,q,weights)
    m=dry[:,START:STOP];base=release[...,START:STOP]
    safe,proof=protection.protect(m,base,raw)
    return {"released":base,"raw":raw,"protected":safe,"half":protection.half(m,base,raw)},proof


@torch.inference_mode()
def score(p,d,out,*,replay=False):
    ref=p["reverse_endpoint"]
    wt=load_weights(ref["path"],ref["sha256"],ref["plan_sha256"],"reverse")
    material=direction.Renderer(p);weights=torch.from_numpy(wt).to("cuda");held=read(p["protection_addresses"]["path"])["held"]
    identity=dict(plan_sha256=d,endpoint_sha256=ref["sha256"],score_device="cuda:0")
    hashes={}
    for label,items in held.items():
        folder=out/label;folder.mkdir(exist_ok=True)
        for i,item in enumerate(items[:1] if replay else items):
            f=folder/f"{i:03}.json";meta=identity|dict(item=item)
            if f.exists() and not replay:
                if any(read(f)[k]!=v for k,v in meta.items()):raise ValueError("Changed registered held recording")
                continue
            cuts=[]
            for offset in item["offsets"][:1] if replay else item["offsets"]:
                allowed(p);data=material.material(item|{"offset":offset});views={}
                for kind,w,t in waveforms(data):
                    allowed(p);ys,proof=evaluate(w,material,weights)
                    x=w[:,START:STOP].to("cuda").double();target=t[...,START:STOP].to("cuda").double()
                    if any(not torch.isfinite(y).all() or not torch.equal(y[3],x.float()-((y[0]+y[1])+y[2])) for y in ys.values()):raise ArithmeticError("Incorrect residual after protection")
                    views[kind]=dict(frames=STOP-START,mix_energy=x.square().sum().item(),target_energy=target.square().sum((1,2)).tolist(),
                        errors={a:(y.double()-target).square().sum((1,2)).tolist() for a,y in ys.items()},hashes={a:direction.tensor_hash(y) for a,y in ys.items()},
                        certificate=proof,exact_residual=True)
                cuts.append(dict(offset=offset,views=views))
            if replay:
                refdoc=read(f)
                if any(refdoc[k]!=v for k,v in meta.items()) or cuts!=refdoc["cuts"][:1]:raise ArithmeticError("Independent protected CUDA rerender differs")
                hashes[label]=sha(f)
            else:save(f,meta|dict(cuts=cuts));print(label,i+1,item["artist"],flush=True)
    if replay:save(out/"recovery-verification.json",dict(plan_sha256=d,endpoint_sha256=ref["sha256"],exact_cuda_replay=True,clips=hashes,physical_inputs=18))


def artist(cuts,a,b):
    scores=direction.earlier.artist(cuts,a,b)
    for name in ("other_solo","other_absent"):
        v=[q["views"][name] for q in cuts];mass=sum(y["mix_energy"] for y in v);truth=sum(y["target_energy"][3] for y in v)
        floor=max(1e-24,mass*1e-8)
        gain=sum(y["errors"][a][3] for y in v);base=sum(y["errors"][b][3] for y in v)
        scores[name]=float(10*np.log10((base+floor)/(gain+floor))) if mass>1e-8 and (name.endswith("_absent") or truth>=1e-5*mass) else None
    return scores


def certificate_counts(docs, key="certificate"):
    totals = dict(blocks=0, changed_blocks=0, all_physical_blocks=0, source_inequalities=0, violations=0)
    for row in docs:
        for cut in row["cuts"]:
            for kind, view in cut["views"].items():
                certificate = view[key]
                totals["all_physical_blocks"] += certificate["blocks"]
                for name in ("source_inequalities", "violations"):
                    totals[name] += certificate[name]
                if kind == "natural":
                    for name in ("blocks", "changed_blocks"):
                        totals[name] += certificate[name]
    return totals


def table(docs,seed,equal,*,pairs=PAIRS,protected_arm="protected",retained_fraction=.5):
    grouped=defaultdict(list)
    for row in docs:
        group=row["item"]["root"];cuts=row["cuts"]
        results={a+"_vs_"+b:artist(cuts,a,b) for a,b in pairs}
        p,r=[results[k]["four_stems"] for k in (protected_arm+"_vs_released","raw_vs_released")]
        results["gain_retention"]={"four_stems":p-retained_fraction*r if p is not None and r is not None else None}
        grouped[group].append(results)
    summaries={}
    first=next(iter(grouped.values()))[0]
    for pair,metrics in first.items():
        summaries[pair]={k:interval({g:[v[pair][k] for v in vals if v[pair][k] is not None] for g,vals in grouped.items()},seed,equal) for k in metrics}
    return summaries,certificate_counts(docs)


def requirements(t,c):
    base=t["protected_vs_released"];ret=t["gain_retention"]["four_stems"]
    ok=all(z["mean"] is not None and sum(z["artists"].values())>=20 for z in [*base.values(),ret])
    return dict(coverage=ok,four=ok and base["four_stems"]["mean"]>=.010 and base["four_stems"]["ci95"][0]>0,
                vocals_other=ok and min(base[k]["mean"] for k in ("vocals","other"))>=0,
                rhythm=ok and min(base[k]["mean"] for k in ("drums","bass"))>=-.007,
                guards=ok and min(base[k]["mean"] for k in KINDS[1:])>=-1e-9,
                retention=ok and ret["mean"]>=0 and ret["ci95"][0]>=-.005,changed=c["changed_blocks"]>.05*c["blocks"],
                certificates=c["violations"]==0 and c["source_inequalities"]==8*c["all_physical_blocks"])


def report(p,d,out):
    held=read(p["protection_addresses"]["path"])["held"];panels={};checks={};coverage={};files={}
    cert=read(out/"recovery-verification.json")
    if not cert["exact_cuda_replay"] or cert["plan_sha256"]!=d:raise ValueError("Missing independent CUDA replay")
    for label,items in held.items():
        docs=[]
        for i,item in enumerate(items):
            f=out/label/f"{i:03}.json";doc=read(f)
            if doc["item"]!=item or doc["plan_sha256"]!=d or [v["offset"] for v in doc["cuts"]]!=item["offsets"] or doc["endpoint_sha256"]!=p["reverse_endpoint"]["sha256"]:raise ValueError("Incomplete held protection panel")
            docs.append(doc);files[label+"/"+f.name]=sha(f)
        metrics,info=table(docs,SEED,label=="studio")
        coverage[label]=info;panels[label]=metrics;checks[label]=requirements(metrics,info)
    save(out/"result.json",dict(plan_sha256=d,endpoint_sha256=p["reverse_endpoint"]["sha256"],panels=panels,criteria=checks,certificates=coverage,files=files,
        qualifies=all(all(v.values()) for v in checks.values()),new_fits=0,optimizer_updates=0))


def main():
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("mode",choices=("score","replay","report"));cli.add_argument("--plan",type=Path,required=True)
    cli.add_argument("--sha256",required=True);cli.add_argument("--output",type=Path,required=True);a=cli.parse_args();p=read(a.plan);r=p["objective"]
    if (sha(a.plan)!=a.sha256 or p["schema"]!=SCHEMA or p["analytic_fits"]!=0 or p["optimizer_updates"]!=0 or
        (r["seed"],r["block_samples"],r["projection_cycles"],r["interior_gain"],r["trial_multipliers"])!=(SEED,protection.BLOCK,protection.CYCLES,.99,list(protection.FACTORS))
        or any(sha(k)!=v for k,v in (p["source_bindings"]|p["input_bindings"]).items())):raise ValueError("Changed protected backward experiment")
    allowed(p)
    if a.mode=="report":report(p,a.sha256,a.output);return
    if os.environ["CUDA_VISIBLE_DEVICES"]!=p["gpu_uuid"] or torch.cuda.device_count()!=1 or not torch.cuda.is_available():raise RuntimeError("Registered GPU unavailable")
    configure(SEED,"cuda")
    if runtime("cuda")!=p["training_runtime"]:raise RuntimeError("Changed CUDA environment")
    score(p,a.sha256,a.output,replay=a.mode=="replay")


if __name__=="__main__":main()
