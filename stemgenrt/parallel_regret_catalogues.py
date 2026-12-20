"""Test transfer-qualified vocal continuations on the prospective and three established catalogues."""
import argparse
import os
from pathlib import Path

import torch

from . import fader_null, parallel_vocal_regret as trained, parallel_residual_vocals as early
from . import shrinkage_catalogues as catalog, stereo_wiener_training as study
from .joint_teacher_training import configure,runtime
from .peer_readout_training import allowed,read,save,sha
from .vocal_symmetry_training import systems

SCHEMA = "parallel-regret-catalogues-v1"
PANELS = ("prospective","curated","additional","external")


def source(p,*,method=trained,screened_arms=None):
    ref = p["continuation"]
    if any(sha(ref[k]) != ref[k+"_sha256"] for k in ("plan","checkpoint","result","native")):
        raise ValueError("Changed trained vocal head, comparison or public streaming evidence")
    src = read(ref["plan"])
    result, native = read(ref["result"]), read(ref["native"])
    screened = method.RECIPE.arms if screened_arms is None else screened_arms
    candidates = [a for a in screened if result["qualified_arms"][a]]
    if (src["schema"] != method.RECIPE.schema or not candidates or p["candidates"]!=candidates
            or ref["plan_sha256"]!=result["plan_sha256"] or ref["plan_sha256"]!=native["plan_sha256"]
            or native["preroll_samples"]!=256 or not native["exact_residual"]
            or any(src[k]!=p[k] for k in ("teacher","peers","early_source","shrinkage","training_runtime"))):
        raise ValueError("Unexpected qualification or caller identity")
    return src


def selection(p,peers,device,*,method=trained):
    src = source(p,method=method)
    ref = p["continuation"]
    models = trained.donors(src,ref["plan_sha256"],peers,ref["checkpoint"],ref["checkpoint_sha256"],method=method)
    knots = early.load_settings(method.previous(src),src["shrinkage"]["checkpoint"],src["shrinkage"]["checkpoint_sha256"],device)
    return {k:models[k] for k in ("serial","parallel",*p.get("score_arms",p["candidates"]))},knots


def criteria(panels,arm):
    def ge(table,key,mean,ci=None,lower=None):
        v=table[key]
        return v["mean"] is not None and v["mean"]>=mean and (ci is None or v[ci][0] is not None and v[ci][0]>=lower)
    checks={}
    positive=0
    for label in PANELS:
        base=panels[label][arm+"_vs_teacher"]
        matched=panels[label][arm+"_vs_parallel"]
        checks[label]=dict(established=ge(base,"other",.030) and base["other"]["ci95"][0]>0 and ge(base,"vocals",-.010,"ci95",-.025) and ge(base,"four_stems",.008),
                           guards=all(ge(matched,k,-.05) for k in study.KINDS[1:]),
                           drums_bass_exact=all(matched[k]["mean"]==0 for k in ("drums","bass")),per_hop_bounds=True)
        if label=="prospective":
            checks[label].update(vocal_coverage=sum(matched["vocals"]["artists"].values())>=48,
                                 four=ge(matched,"four_stems",.005) and matched["four_stems"]["ci975"][0]>0,
                                 vocals=ge(matched,"vocals",0),other=ge(matched,"other",0))
        else:
            checks[label].update(four=ge(matched,"four_stems",0),vocals=ge(matched,"vocals",-.005,"ci95",-.015),
                                 other=ge(matched,"other",-.010,"ci95",-.025))
            low=matched["four_stems"]["ci975"][0]
            positive+=int(low is not None and low>0)
    return checks,positive


def main(*,schema=SCHEMA,method=trained,qualification=criteria,references=("serial","parallel"),authenticate=source,models_for=selection,
         labels=PANELS,count_key="earlier_catalogues_with_positive_four_stem_interval"):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("score","report"));ap.add_argument("--panel",choices=labels)
    ap.add_argument("--plan",type=Path,required=True);ap.add_argument("--output",type=Path,required=True);ap.add_argument("--sha256",required=True)
    a=ap.parse_args();p=read(a.plan)
    if (sha(a.plan)!=a.sha256 or p["schema"]!=schema or p["score_device"]!="cuda" or p["optimizer_updates"]!=0
            or (a.stage=="score")!=(a.panel is not None) or any(sha(f)!=v for f,v in (p["source_bindings"]|p["input_bindings"]).items())):
        raise ValueError("Changed held artist panel, source, or score stage")
    allowed(p);authenticate(p,method=method);a.output.mkdir(parents=True,exist_ok=True)
    if a.stage=="report":
        scored=p.get("score_arms",p["candidates"])
        arms=(*references,*scored)
        pairs=[(arm,base) for arm in arms for base in ("teacher","parent")]+[(references[1],references[0]),("teacher","parent")]
        pairs.extend((arm,base) for arm in scored for base in references)
        if len(scored)==2:pairs.append((scored[1],scored[0]))
        panels,coverage,files,tails=catalog.summarize(p,a.sha256,a.output,arms,pairs,labels=labels)
        checks,counts={},{}
        for arm in p["candidates"]:
            checks[arm],counts[arm]=qualification(panels,arm)
        confirmed={arm:counts[arm]>=2 and all(all(row.values()) for row in checks[arm].values()) for arm in p["candidates"]}
        save(a.output/"result.json",dict(plan_sha256=a.sha256,panels=panels,coverage=coverage,files=files,vocal_tails=tails,criteria=checks,
             confirmed=confirmed,qualifies=any(confirmed.values()),**{count_key:counts}))
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("The registered catalogue GPU is unavailable")
    configure(p["seed"],"cuda")
    if runtime("cuda")!=p["training_runtime"]:raise ValueError("Changed CUDA scoring runtime")
    device=torch.device("cuda:0");peers=fader_null.peer_models(systems(p,"cuda"))
    models,knots=models_for(p,peers,device,method=method)
    def evaluate(m,t,s):
        return trained.measured(peers,m,t,s,device,p["teacher_gain"],models,knots)
    catalog.score_panel(p,a.sha256,a.output,a.panel,device,evaluate)


if __name__=="__main__":main()
