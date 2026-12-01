"""Calibrate two vocal parameter averages and evaluate the sealed strengths on separate artists."""
import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import checkpoint, vocal_continuation_average as average
from .bass_agreement import load_gate
from .bass_coherence_training import load_streams
from .filtered_bass import FilteredBassSeparator
from .joint_residual_training import check_track, read_audio
from .mask_teacher_training import render
from .peer_readout_training import allowed, read, record_lock, save, sha

METRICS = ("ordinary Vocals", "physical Other", "quiet backing Other", "isolated Vocals", "absent Vocals level",
           "ordinary Bass", "isolated Bass", "Other boundary error", "Other high-frequency error")


def label(arm, fraction):
    return f"{arm}-{fraction:g}"


def models_for(p, out, split, device):
    release, bass, tracks = load_streams(p, "cpu")
    filt = p["filter"]
    gate = load_gate(filt["path"], filt["sha256"], "conditional", p["child_state_sha256"])
    filtered = FilteredBassSeparator(bass, gate).eval().requires_grad_(False).to(device)
    ordinary = release["vocals"]
    candidates, signatures = average.load_continuations(ordinary, p["vocal_continuations"])
    vocal = {"filtered": ordinary}
    if split == "fit":
        for arm in average.ARMS:
            for strength in average.STRENGTHS[1:]:
                vocal[label(arm, strength)] = average.blend(ordinary, candidates, arm, strength)
    else:
        w = read(out/"weights.json")
        if (w["schema"] != average.SCHEMA or w["plan_sha256"] != p["_digest"] or w["continuations"] != signatures
                or w["base_state_sha256"] != checkpoint.state_sha256(ordinary.state_dict())):
            raise ValueError("Fitted vocal strengths do not match this transfer")
        for arm in average.ARMS:
            v = w["arms"][arm]
            model = average.blend(ordinary, candidates, arm, v["strength"])
            if checkpoint.state_sha256(model.state_dict()) != v["state_sha256"]:
                raise ValueError("The sealed vocal endpoint changed")
            vocal[arm] = model
    return tracks, release["bass"].to(device), release["drums"].to(device), filtered, {k:m.to(device) for k,m in vocal.items()}


def energy(a):
    return a.double().square().sum((1,2))


@torch.inference_mode()
def measure(p, track, item, systems, seen, device, *, render_vocals=None):
    _, original_bass, drums, filtered, vocals = systems
    warm = p["warmup_samples"]
    roles = ["release", *vocals]
    signal = torch.zeros(7, dtype=torch.float64, device=device)
    errors = torch.zeros(len(roles), len(METRICS), dtype=torch.float64, device=device)
    activity = torch.zeros(3, dtype=torch.int64, device=device)
    window = torch.hann_window(2048, periodic=True, dtype=torch.float64, device=device)
    for offset in item["offsets"]:
        allowed(p)
        refs = read_audio(track, offset, p, seen)
        m,b,v,o = (refs[k].to(device) for k in ("mixture", "bass", "vocals", "other"))
        quiet, absent = b + .25*(m-b), m-v
        audio = torch.stack((m, quiet, v, absent))
        bx = torch.stack((m, quiet, b))
        sc = audio[..., warm:]
        truth = torch.stack((v,o,.25*o,v,torch.zeros_like(v),b,b))[..., warm:].double()
        en = energy(truth)
        en[4] = energy(sc[3:4])[0]
        signal += en
        activity += (truth[[0,1,5],:,:176400].reshape(3,2,4,44100).square().mean((1,3)) >= 1e-5).sum(1)
        d = render(drums, audio[:2], warm)
        base_b = render(original_bass, bx, warm)
        deploy = filtered.render(F.pad(bx, (0,128)))
        start = warm + 128
        if not torch.equal(deploy.delayed_mixture[..., start:], bx[..., warm:]):
            raise ValueError("Lost filtered Bass alignment or EOF flush")
        filt_b = deploy.deployed[:,0,:,start:]
        voice_outputs = ({name:render(model, audio, warm) for name, model in vocals.items()}
                         if render_vocals is None else render_vocals(audio, warm))
        if voice_outputs.keys() != vocals.keys():
            raise ValueError("Rendered vocal roles differ from the registered measurement")
        for i, name in enumerate(roles):
            voice = voice_outputs["filtered" if name == "release" else name]
            bass = base_b if name == "release" else filt_b
            other = sc[:2] - ((d + bass[:2]) + voice[:2])
            pred = torch.stack((voice[0],other[0],other[1],voice[2],voice[3],bass[0],bass[2]))
            delta = pred.double() - truth
            errors[i,:7] += energy(delta)
            e = delta[1]
            errors[i,7] += (e[:,128::128]-e[:,127:-1:128]).square().sum()
            spec = torch.fft.rfft(e.unfold(-1,2048,1024)*window)
            errors[i,8] += spec[...,math.ceil(4000*2048/44100):].abs().square().sum()
    if not torch.equal(errors[1:,5:7],errors[1:2,5:7].expand_as(errors[1:,5:7])):
        raise ValueError("Vocal blending changed the filtered Bass")
    return {"roles":roles, "signal":signal.tolist(), "errors":errors.tolist(), "active":activity.tolist()}


def collect(p, out, split, device, indices=None):
    systems = models_for(p,out,split,device)
    target=out/split/device
    target.mkdir(exist_ok=True,parents=True)
    seen=set()
    for i, item in enumerate(p[split]):
        if indices is not None and i not in indices:
            continue
        allowed(p)
        track=systems[0][item["id"]]
        check_track(track,item)
        path=target/f"{i:03d}.json"
        key=dict(item,plan_sha256=p["_digest"],device=device,weights_sha256=sha(out/"weights.json") if split=="transfer" else None)
        with record_lock(path.with_suffix(".lock")):
            if path.exists():
                if any(read(path).get(k)!=v for k,v in key.items()):
                    raise ValueError("Saved vocal measurements have a different identity")
            else:
                save(path,key|measure(p,track,item,systems,seen,device))
        print(split,device,i+1,track.name,flush=True)


def observations(p,out,split,device):
    rows,files=[],{}
    for i,item in enumerate(p[split]):
        f=out/split/device/f"{i:03d}.json"
        r=read(f)
        if (any(r.get(k)!=v for k,v in item.items()) or r["plan_sha256"]!=p["_digest"] or r["device"]!=device
                or split=="transfer" and r["weights_sha256"]!=sha(out/"weights.json")):
            raise ValueError("Unknown vocal calibration observation")
        rows.append(r);files[f.name]=sha(f)
    return rows,files


def delta(row,arm,base):
    errors=np.asarray(row["errors"])
    a,b=(row["roles"].index(k) for k in (arm,base))
    score=np.clip(10*np.log10((np.asarray(row["signal"])+1e-12)/(errors[:,:7]+1e-12)),-60,60)
    d=score[a]-score[b]
    power=10*np.log10((errors[a]+1e-12)/(errors[b]+1e-12))
    d[4]=power[4]
    return np.r_[d,power[7:]]


def fit(p,out):
    rows,files=observations(p,out,"fit",p["fit_device"])
    rows=[r for r in rows if min(r["active"])>0]
    groups={k:[r for r in rows if r["root"]==k] for k in sorted({r["root"] for r in p["fit"]})}
    if len(groups)!=2 or min(map(len,groups.values()))<8:
        raise ValueError("The calibration needs eight active artists in each registered corpus")
    release,bass,_=load_streams(p,"cpu")
    parent=release["vocals"]
    models,signatures=average.load_continuations(parent,p["vocal_continuations"])
    arms={}
    for arm in average.ARMS:
        curve=[]
        for a in average.STRENGTHS:
            role="filtered" if a==0. else label(arm,a)
            means=np.mean([np.mean([delta(r,role,"filtered") for r in records],axis=0) for records in groups.values()],axis=0)
            valid=means[2]>=-.05 and means[3]>=-.10 and means[4]<=.25 and max(means[7:])<=.10
            curve.append({"strength":a,"balanced_mean_db":means.tolist(),"eligible":bool(valid),"objective":float(means[:2].mean())})
        best=max((v for v in curve if v["eligible"]),key=lambda v:(v["objective"],-v["strength"]))
        endpoint=average.blend(parent,models,arm,best["strength"])
        arms[arm]={"strength":best["strength"],"state_sha256":checkpoint.state_sha256(endpoint.state_dict()),"fit_curve":curve}
    filt=p["filter"]
    gate=load_gate(filt["path"],filt["sha256"],"conditional",p["child_state_sha256"])
    context={s:checkpoint.state_sha256(m.state_dict()) for s,m in
             {"drums":release["drums"],"bass":FilteredBassSeparator(bass,gate),"vocals":parent}.items()}
    result={"schema":average.SCHEMA,"plan_sha256":p["_digest"],"context_states":context,"fit_artist_files":files,"scored_fit_artists":len(rows),
            "base_state_sha256":checkpoint.state_sha256(parent.state_dict()),"continuations":signatures,"arms":arms}
    f=out/"weights.json"
    if f.exists() and read(f)!=result:raise ValueError("Fitted strengths changed after sealing")
    save(f,result)


def report(p,out,device):
    rows,files=observations(p,out,"transfer",device)
    rows=[r for r in rows if min(r["active"])>0]
    groups={k:np.flatnonzero([r["root"]==k for r in rows]) for k in sorted({r["root"] for r in p["transfer"]})}
    checks={"coverage":len(groups)==2 and min(map(len,groups.values()))>=8};effects={}
    if all(len(ix) for ix in groups.values()):
        rng=np.random.default_rng(p["seed"])
        draws=np.concatenate([rng.choice(ix,(20000,len(ix))) for ix in groups.values()],axis=1)
        for arm,base in (("four_recipe","default"),("four_recipe","filtered"),("four_recipe","release"),("default","filtered")):
            a=np.asarray([delta(r,arm,base) for r in rows])
            metrics=np.c_[a[:,0],a[:,1],a[:,:2].mean(1)]
            effects[arm+"_minus_"+base]={"mean_db":a.mean(0).tolist(),"vocal_other_joint_ci95":np.percentile(metrics[draws].mean(1),[2.5,97.5],axis=0).tolist(),
                "joint_db":float(metrics[:,2].mean()),"per_corpus":{k:a[ix].mean(0).tolist() for k,ix in groups.items()}}
        top=effects["four_recipe_minus_filtered"];m=top["mean_db"];matched=effects["four_recipe_minus_default"]
        checks.update(nonzero=read(out/"weights.json")["arms"]["four_recipe"]["strength"]>0,
            other=m[1]>=.03 and top["vocal_other_joint_ci95"][0][1]>0,
            per_corpus=min(v[1] for v in top["per_corpus"].values())>0,vocals=m[0]>=0,
            matched=matched["joint_db"]>=.015 and matched["vocal_other_joint_ci95"][0][2]>0,
            quiet=m[2]>=-.05,solo=m[3]>=-.10,absent=m[4]<=.25,
            unchanged_bass=all(x==0. for x in m[5:7]),bandwidth=max(m[7:])<=.10)
    save(out/"transfer"/device/"result.json",{"plan_sha256":p["_digest"],"weights_sha256":sha(out/"weights.json"),
         "device":device,"metrics":METRICS,"artist_files":files,"eligible_artists":len(rows),"per_corpus":{k:len(ix) for k,ix in groups.items()},
         "checks":checks,"effects":effects,"advance_to_development":all(checks.values())})


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("statistics","fit","transfer","report"))
    ap.add_argument("--plan",type=Path,required=True);ap.add_argument("--sha256",required=True)
    ap.add_argument("--output",type=Path,required=True);ap.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    a=ap.parse_args();p=read(a.plan)
    if (sha(a.plan)!=a.sha256 or p["schema"]!=average.SCHEMA or tuple(p["strengths"])!=average.STRENGTHS
            or len({r["artist"] for r in p["fit"]+p["transfer"]})!=len(p["fit"])+len(p["transfer"])
            or any(sha(f)!=h for f,h in (p["source_bindings"]|p["input_bindings"]).items())):
        raise ValueError("Supply the sealed vocal fitting and transfer protocol")
    allowed(p);p["_digest"]=a.sha256;a.output.mkdir(exist_ok=True,parents=True)
    from .joint_teacher_training import configure
    configure(p["seed"],a.device if a.stage in ("statistics", "transfer") else "cpu")
    if a.stage=="statistics":
        if a.device!=p["fit_device"]:raise ValueError("Require the registered calibration backend")
        collect(p,a.output,"fit",a.device)
    elif a.stage=="transfer":collect(p,a.output,"transfer",a.device)
    elif a.stage=="fit":
        with record_lock(a.output/"fit.lock"):fit(p,a.output)
    else:report(p,a.output,a.device)
