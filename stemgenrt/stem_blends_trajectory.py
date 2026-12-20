"""Fixed development previews at specified optimizer steps. Never select a checkpoint."""
from functools import partial
from pathlib import Path
import math

import torch

from . import recurrent_screen as core, recurrent_screen_evaluation as base
from . import stem_blends as mix
from .peer_readout_training import read,save,sha

MARKS=(140,560,1120,1680,2240)
METHODS=("release","start",*mix.ARMS)


def slots(p):
    """Use the first excerpt of each pre-existing control artist."""
    order=[(panel,index) for panel in base.data.PANELS for index in sorted(base.controls(p["held"][panel]))]
    if len(order)!=32 or len({p["held"][s][i]["artist"] for s,i in order})!=32:
        raise ValueError("Expected 32 distinct development artists")
    return order


def compare(p,records,*,methods=METHODS):
    if (len(methods)<3 or methods[:2]!=("release","start")
            or len(set(methods))!=len(methods)):
        raise ValueError("Expected release, start and distinct live candidates")
    """Compare against exactly the same recordings and released waveforms."""
    ref=p["frozen_result"]
    if sha(ref["path"])!=ref["sha256"]:
        raise ValueError("Incorrect baseline")
    pins=read(ref["path"])["files"]
    total={k:0. for k in methods}
    for (name,i),current in zip(slots(p),records,strict=True):
        entry=f"{name}/{i:03}.json.gz"
        path=Path(ref["path"]).parent/entry
        if sha(path)!=pins[entry] or p["input_bindings"].get(str(path))!=pins[entry]:
            raise ValueError("Unverified preview recording")
        original=base.study.compressed(path)["cuts"][0]["natural"]
        if (current["input"]!=original["input"] or current["aligned"]!=original["aligned"]
                or current["outputs"]["release"]!=original["outputs"]["release"]
                or tuple(current["outputs"])!=methods or tuple(current["whole"]["error"])!=methods):
            raise ArithmeticError("Different preview inputs or release")
        for k in methods:
            values=current["whole"]["error"][k]
            if len(values)!=4 or any(x<0. or not math.isfinite(x) for x in values):
                raise ValueError("Invalid preview errors")
            total[k]+=math.fsum(values)
    if min(total.values())<=0.:
        raise ValueError("Undefined development gain")
    return {k:10.*math.log10(total["start"]/total[k]) for k in methods}


def verify(p,h,out,upto,endpoint=None,*,methods=METHODS):
    result=[]
    for step in MARKS:
        if step>upto:
            break
        path=out/f"trajectory-{step}.json"
        q=read(path)
        if (path.is_symlink() or q["step"]!=step or q["plan_sha256"]!=h
                or q["pooled_db"]!=compare(p,q["records"],methods=methods) or not q["diagnostic_only"]
                or q["device"]!="cuda:0" or len(q["logical_state"])!=64
                or (step==mix.STEPS and endpoint is not None and q["logical_state"]!=endpoint)):
            raise ValueError("Invalid development preview")
        result.append(sha(path))
    return result


@torch.no_grad()
def measure(p,h,out,peers,ema,step,logical,*,methods=METHODS):
    """Read the current moving averages on a fixed sample without touching optimizer state."""
    if step not in MARKS:
        raise ValueError("Unregistered preview step")
    guard=partial(base.train.require_cuda,p)
    guard()
    if tuple(ema)!=methods[2:]:
        raise ValueError("Preview arms and fitted candidates differ")
    tracks=base.data.base.corpus.tracks(p)
    items=[]
    with torch.random.fork_rng(devices=[0]):
        head=core.seed_head(p,"start",base.DEV)
        for panel,index in slots(p):
            guard()
            row=p["held"][panel][index]
            clip=base.data.audio(p,tracks,panel,row)[0]
            x,t=(v.unsqueeze(0).to(base.DEV) for v in base.intervention(clip,"natural"))
            fixed=base.playback_rows(peers,x,t,guard)
            estimates={"release":core.refine(fixed,None,"release"),"start":core.refine(fixed,head,"start")}
            for arm in methods[2:]:
                model=ema[arm]
                if model.training or any(t.requires_grad for t in model.parameters()):
                    raise ValueError("Expected the frozen moving averages")
                features=base.playback_rows(model["workers"],x,t,guard)
                estimates[arm]=core.refine(features,model["head"],"joint")
            record,=base.measurements(x,x[...,core.WARM:],t[...,core.WARM:],estimates,methods)
            items.append(record)
    metrics=compare(p,items,methods=methods)
    expected=dict(step=step,plan_sha256=h,logical_state=logical,device="cuda:0",
                  records=items,pooled_db=metrics,diagnostic_only=True)
    path=out/f"trajectory-{step}.json"
    if not path.exists():
        save(path,expected)
    if path.is_symlink() or read(path)!=expected:
        raise ArithmeticError("Inconsistent preview replay")
    guard()
    print("Fixed development subset",step,metrics,flush=True)
