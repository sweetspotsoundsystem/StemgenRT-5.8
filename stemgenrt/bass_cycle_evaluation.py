"""Test a fixed, past-only Bass waveform correction on original multitracks and known drum edits."""
import argparse
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import bass_cycle_continuation as cycle, fader_null
from .joint_residual_training import check_track, read_audio
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, record_lock, save, sha
from .vocal_symmetry_training import systems

ARMS=("parent","attenuation","continuation")
METRICS=("ordinary_bass","ordinary_other","active_low_bass","drum_spill","bass_solo","bass_absent")
PAIRS=(("continuation","parent"),("continuation","attenuation"),("attenuation","parent"))
DRUM_CHANGE=math.expm1(math.log(10)*3/20)


def aligned(child,waves,warm):
    a=child.render(waves[...,:warm])
    b=child.render(F.pad(waves[...,warm:],(0,cycle.HOP)),a.state)
    delayed=torch.cat((a.delayed_mixture[...,cycle.HOP:],b.delayed_mixture),-1)
    if not torch.equal(delayed,waves):raise ArithmeticError("Incorrect physical stream alignment")
    return torch.cat((a.deployed[:,0,...,cycle.HOP:],b.deployed[:,0]),-1)


def energy(wave):
    return float(wave.double().square().sum())


@torch.inference_mode()
def passage(plan,net,raw,guard):
    warm=plan["warmup_samples"]
    mix,bass,drums,other=(raw[k].cuda() for k in ("mixture","bass","drums","other"))
    delta=drums*DRUM_CHANGE
    cells=[mix,mix+delta]
    if guard:cells.extend((bass,mix-bass))
    waves=torch.stack(cells)
    pred={s:aligned(net[s],waves,warm) for s in ("drums","bass","vocals")}
    fixed=cycle.correct(pred["bass"],pred["drums"])
    active=fixed.gain[0,warm:]>=.02
    low_truth=cycle.lowpass(bass)[...,warm:]
    targets=dict(ordinary_bass=energy(bass[...,warm:]),ordinary_other=energy(other[...,warm:]),
                 active_low_bass=energy(low_truth[:,active]),drum_spill=energy(delta[...,warm:]))
    counts={label:2*plan["scored_samples"] for label in targets}
    counts["active_low_bass"]=2*int(active.sum())
    if guard:
        targets.update(bass_solo=targets["ordinary_bass"],bass_absent=energy(waves[3,:,warm:]))
        counts.update(bass_solo=counts["ordinary_bass"],bass_absent=counts["ordinary_bass"])
    errors={};conservation={}
    for name,estimate in zip(ARMS,(pred["bass"],fixed.attenuation,fixed.bass),strict=True):
        subtotal=(pred["drums"]+estimate)+pred["vocals"]
        residual=waves-subtotal
        closure=float((pred["drums"].double()+estimate.double()+pred["vocals"].double()+residual.double()-waves).abs().max())
        if closure>2e-6:raise ArithmeticError("Residual Other failed to conserve the mixture")
        conservation[name]=closure
        diff=estimate[0]-bass
        errors[name]=dict(ordinary_bass=energy(diff[...,warm:]),ordinary_other=energy((residual[0]-other)[...,warm:]),
            active_low_bass=energy(cycle.lowpass(diff)[...,warm:][:,active]),drum_spill=energy((estimate[1]-estimate[0])[...,warm:]))
        if guard:
            errors[name].update(bass_solo=energy((estimate[2]-bass)[...,warm:]),bass_absent=energy(estimate[3,...,warm:]))
    return dict(targets=targets,counts=counts,errors=errors,closure=conservation,
                dry_active_samples=int(active.sum()),dry_mean_gain=float(fixed.gain[0,warm:].double().mean()))


@torch.inference_mode()
def score(plan,digest,out):
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=plan["gpu_uuid"] or torch.cuda.device_count()!=1:
        raise RuntimeError("The cycle assessment requires its registered CUDA device")
    configure(plan["seed"],"cuda")
    if runtime("cuda")!=plan["training_runtime"]:raise RuntimeError("Changed numerical runtime")
    children=systems(plan,"cuda");net=fader_null.peer_models(children);seen=set()
    for label in ("discovery","primary"):
        directory=out/label;directory.mkdir(exist_ok=True)
        for i,item in enumerate(plan[label]):
            allowed(plan);f=directory/f"{i:03}.json";track=children[0][item["id"]];check_track(track,item)
            with record_lock(f.with_suffix(".lock")):
                if f.exists():
                    prev=read(f)
                    if prev["plan_sha256"]!=digest or prev["item"]!=item or prev["device"]!="cuda:0":
                        raise ValueError("Saved artist belongs to another study")
                    continue
                rows=[]
                for j,point in enumerate(item["passages"]):
                    allowed(plan);at=point["offset"]
                    sound=read_audio(track,at,plan,seen)
                    rows.append(dict(offset=at,**passage(plan,net,sound,j in (0,len(item["passages"])-1))))
                save(f,dict(plan_sha256=digest,item=item,rows=rows,device=str(next(net.parameters()).device)))
            print(label,i+1,item["artist"],sum(x["dry_active_samples"] for x in rows),flush=True)


def summarize(artists,seed):
    report={}
    for candidate,baseline in PAIRS:
        comparisons={}
        for metric in METRICS:
            values=[]
            for artist in artists:
                active=[r for r in artist["rows"] if r["counts"].get(metric,0) and r["targets"][metric]>1e-5*r["counts"][metric]]
                if not active:continue
                def total(role):
                    return max(1e-24,math.fsum(x["errors"][role][metric] for x in active))
                values.append(10*math.log10(total(baseline)/total(candidate)))
            x=np.asarray(values);rng=np.random.default_rng(seed)
            if len(x):
                boots=x[rng.integers(len(x),size=(20000,len(x)))].mean(1)
                comparisons[metric]=dict(artists=len(x),mean=float(x.mean()),ci95=np.quantile(boots,[.025,.975]).tolist(),positive=int((x>0).sum()))
            else:comparisons[metric]=dict(artists=0,mean=None,ci95=[None,None],positive=0)
        report[candidate+"_vs_"+baseline]=comparisons
    return report


def report(plan,digest,out):
    panels={};files={};counts={}
    for label in ("discovery","primary"):
        artists=[]
        for i,item in enumerate(plan[label]):
            f=out/label/f"{i:03}.json";doc=read(f)
            if (doc["plan_sha256"]!=digest or doc["item"]!=item or doc["device"]!="cuda:0" or
                    [x["offset"] for x in doc["rows"]]!=[x["offset"] for x in item["passages"]]):
                raise ValueError("Invalid artist evidence")
            artists.append(doc);files[label+"/"+f.name]=sha(f)
        panels[label]=summarize(artists,plan["seed"])
        counts[label]=dict(artists=len(artists),passages=sum(len(x["rows"]) for x in artists),
                           gate_active_samples=sum(q["dry_active_samples"] for d in artists for q in d["rows"]))
    primary=panels["primary"];base=primary["continuation_vs_parent"];atten=primary["continuation_vs_attenuation"]
    def value(row,metric,ci=False):
        num=row[metric]["ci95"][0] if ci else row[metric]["mean"]
        return num if num is not None else -math.inf
    tests=dict(coverage=min(base[k]["artists"] for k in METRICS)>=8,
               original_bass=value(base,"ordinary_bass")>=.05 and value(base,"ordinary_bass",True)>0,
               beats_attenuation=value(atten,"ordinary_bass",True)>0,active_low=value(base,"active_low_bass")>0,
               drum_spill=value(base,"drum_spill")>=.10,other=value(base,"ordinary_other")>=-.03,
               guards=min(value(base,"bass_solo"),value(base,"bass_absent"))>=-.10)
    save(out/"result.json",dict(plan_sha256=digest,panels=panels,coverage=counts,files=files,criteria=tests,qualifies=all(tests.values()),optimizer_updates=0))
    print(counts,tests,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("score","report"));cli.add_argument("--plan",type=Path,required=True)
    cli.add_argument("--sha256",required=True);cli.add_argument("--output",type=Path,required=True)
    a=cli.parse_args();p=read(a.plan)
    if sha(a.plan)!=a.sha256 or p["schema"]!="bass-cycle-continuation-v1" or p["optimizer_updates"]!=0:
        raise ValueError("Invalid cycle protocol")
    if any(sha(f)!=h for f,h in (p["source_bindings"]|p["input_bindings"]).items()):
        raise ValueError("Changed source or registered input")
    allowed(p);a.output.mkdir(exist_ok=True,parents=True)
    (score if a.stage=="score" else report)(p,a.sha256,a.output)

if __name__=="__main__":main()
