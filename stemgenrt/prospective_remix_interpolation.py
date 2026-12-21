"""Test one fixed native parameter midpoint and its trained endpoints on new commercial artists."""
import argparse
import copy
import os
from pathlib import Path

import torch

from . import accompaniment_invariant_vocals as fitted, bass_mask_pilot as paired, bass_recurrent_mask_interpolation as interpolation
from . import checkpoint,fader_null,parallel_residual_vocals as early,parallel_vocal_regret as trained
from . import shrinkage_catalogues as catalog,solo_routing_catalogues as stats,stereo_wiener_training as study
from . import vocal_correction_shrinkage as shrink
from .joint_teacher_training import configure,runtime
from .peer_readout_training import allowed,read,record_lock,save,sha
from .vocal_symmetry_training import systems

SCHEMA="prospective-remix-interpolation-v1"
ARMS=("halfway","full","original")
PANEL="prospective"
ORIGIN="prospective_remix_interpolation"


def source(p):
    ref=p["trained_source"]
    if p["schema"]!=SCHEMA or p["fraction"]!=.5 or any(sha(ref[k])!=ref[k+"_sha256"] for k in ("plan","checkpoint","result","native")):
        raise ValueError("Changed candidate sources or halfway fraction")
    src=read(ref["plan"]);score=read(ref["result"]);native=read(ref["native"])
    if (src["schema"]!=fitted.RECIPE.schema or ref["arm"]!=fitted.RECIPE.arms[0] or not score["qualified_arms"][ref["arm"]]
            or ref["plan_sha256"]!=score["plan_sha256"] or ref["plan_sha256"]!=native["plan_sha256"] or not native["exact_residual"]
            or any(src[k]!=p[k] for k in ("peers","teacher","shrinkage","projected_reference","early_source","teacher_gain"))):
        raise ValueError("The trained midpoint must use the qualified recurrent and mask donor")
    return src


def endpoints(p,peers):
    src=source(p);ref=p["trained_source"]
    original=shrink.source(fitted.previous(src),peers)
    full=fitted.deploy(src|{"active_digest":ref["plan_sha256"]},peers,ref["checkpoint"],ref["checkpoint_sha256"],ref["arm"])["vocals"]
    return original,full


def subset(child,names):
    chosen={"vocals."+k:v for k,v in child.named_parameters() if "vocals."+k in names}
    if tuple(chosen)!=tuple(names):raise ValueError("The trained and original vocal parameter groups differ")
    return chosen


def combine(initial,final,device):
    if torch.device(device).type!="cuda":raise RuntimeError("Experimental parameter interpolation requires CUDA")
    if tuple(initial)!=tuple(final) or not initial or any(w.device.type!="cuda" or final[k].device!=w.device for k,w in initial.items()):
        raise ValueError("The registered trainable tensors must share the designated GPU")
    return {k:interpolation.mix_tensor(v,final[k],.5) for k,v in initial.items()}


@torch.no_grad()
def make(p,plan_sha,peers,out,replay):
    original,full=endpoints(p,peers);names=fitted.parameters(peers);base=subset(original,names);adapted=subset(full,names)
    old,updated=original.state_dict(),full.state_dict()
    if any(not torch.equal(v,updated[k]) for k,v in old.items() if "vocals."+k not in names):
        raise ValueError("A supposed frozen donor tensor was modified")
    device=next(peers.parameters()).device
    values=combine(base,adapted,device);digest=checkpoint.state_sha256(values)
    lineage={"original":checkpoint.state_sha256(old),"full":checkpoint.state_sha256(updated)}
    w=out/"midpoint.pt"
    if replay or w.exists():
        stored=torch.load(w,map_location="cpu",weights_only=True)
        if (stored["plan_sha256"]!=plan_sha or stored["device"]!="cuda:0" or stored["endpoints"]!=lineage or stored["state_sha256"]!=digest
                or checkpoint.state_sha256(stored["parameters"])!=digest):
            raise ValueError("Restored midpoint differs from CUDA reconstruction")
    else:
        checkpoint._atomic_save(w,dict(schema=SCHEMA,plan_sha256=plan_sha,source=p["trained_source"],endpoints=lineage,
                                        fraction=.5,device=str(device),state_sha256=digest,parameters={k:v.cpu() for k,v in values.items()}))
    models=load(p,plan_sha,peers,w,sha(w))
    states={k:checkpoint.state_sha256(v.state_dict()) for k,v in models.items()}
    ep=dict(plan_sha256=plan_sha,checkpoint_sha256=sha(w),device=str(device),states=states,interpolated_tensors=len(values),
            parameter_elements=sum(v.numel() for v in values.values()),fraction=.5,optimizer_updates=0)
    if replay:
        if ep!=read(out/"endpoint.json"):raise ValueError("Midpoint or endpoint weights changed")
        save(out/"recovery-verification.json",dict(plan_sha256=plan_sha,endpoint_sha256=sha(out/"endpoint.json"),states=states,exact_cuda_midpoint=True))
    else:save(out/"endpoint.json",ep)


def load(p,plan_sha,peers,path,h):
    if sha(path)!=h:raise ValueError("Changed midpoint checkpoint")
    q=torch.load(path,map_location="cpu",weights_only=True);original,full=endpoints(p,peers)
    ids={k:checkpoint.state_sha256(v.state_dict()) for k,v in (("original",original),("full",full))}
    if (q["schema"]!=SCHEMA or q["plan_sha256"]!=plan_sha or q["source"]!=p["trained_source"] or q["fraction"]!=.5 or q["device"]!="cuda:0"
            or q["endpoints"]!=ids or q["state_sha256"]!=checkpoint.state_sha256(q["parameters"])):
        raise ValueError("Different fitted endpoints, tensor group or interpolation record")
    middle=copy.deepcopy(original).eval().requires_grad_(False);names=fitted.parameters(peers)
    paired.apply_heads(middle,q["parameters"],parameters=lambda c:subset(c,names))
    middle.provenance[ORIGIN]=dict(plan_sha256=plan_sha,checkpoint_sha256=h,arm="halfway",fraction=.5,parents=p["peers"],endpoint_states=ids)
    return dict(halfway=middle,full=full,original=original)


def settings(p,device):
    src=source(p);r=p["shrinkage"]
    return early.load_settings(fitted.previous(src),r["checkpoint"],r["checkpoint_sha256"],device)


def streaming_session(plan_path,plan_sha,path,h,arm,graph,graph_sha,*,trace=None):
    if sha(plan_path)!=plan_sha or sha(path)!=h or arm not in ARMS:raise ValueError("Changed native prospective playback identity")
    p=read(plan_path);src=source(p);ref=p["trained_source"]
    if arm=="full":return fitted.streaming_session(ref["plan"],ref["plan_sha256"],ref["checkpoint"],ref["checkpoint_sha256"],ref["arm"],graph,graph_sha,trace=trace)
    if arm=="original":
        old=fitted.previous(src)
        if sha(graph)!=graph_sha or graph_sha!=old["parallel_graphs"]["donor"]["sha256"]:raise ValueError("Wrong original donor graph")
        return early.ParallelSession.from_plan(p["early_source"]["plan"],p["early_source"]["plan_sha256"],trace=trace)
    q=torch.load(path,map_location="cpu",weights_only=True)
    if q["schema"]!=SCHEMA or q["plan_sha256"]!=plan_sha or q["state_sha256"]!=checkpoint.state_sha256(q["parameters"]) or q["source"]!=ref:
        raise ValueError("Changed halfway checkpoint lineage")
    old=fitted.previous(src);graphs=old["parallel_graphs"]|{"donor":{"path":str(graph),"sha256":graph_sha}}
    expected=dict(plan_sha256=plan_sha,checkpoint_sha256=h,arm="halfway",fraction=.5,endpoint_states=q["endpoints"])
    return early.ParallelSession.from_graphs(graphs,p["teacher_gain"],settings(p,"cpu"),ORIGIN,expected,trace=trace)


def decisions(table,strata,coverage):
    def ge(t,k,value):
        m=t[k]["mean"];return m is not None and m>=value
    tests={}
    for arm in ("halfway","full"):
        pair=arm+"_vs_original";t=table[pair];lower=strata[pair]["lower_vocal_level"]
        tests[arm]=dict(coverage=coverage["artists"]>=96 and all(v>=48 for v in t["vocals"]["artists"].values()) and len(t["vocals"]["artists"])==2,
                        other=ge(t,"other",.025) and t["other"]["ci95"][0]>0,four=ge(t,"four_stems",.006) and t["four_stems"]["ci95"][0]>0,
                        vocals=ge(t,"vocals",0) and t["vocals"]["ci95"][0]>=-.010,lower_vocals=ge(lower,"vocals",-.005) and lower["vocals"]["ci95"][0]>=-.020,
                        interventions=all(t[k]["mean"] is None or ge(t,k,-.05) for k in study.KINDS[1:]),
                        stems=t["drums"]["mean"]==t["bass"]["mean"]==0,per_hop_bounds=True)
    h=table["halfway_vs_full"];l=strata["halfway_vs_full"]["lower_vocal_level"]
    preference=all(tests["halfway"].values()) and ge(l,"vocals",.002) and ge(h,"other",-.05) and ge(h,"four_stems",-.012)
    return tests,preference


def report(p,d,out):
    pairs=[(a,b) for a in ARMS for b in ("teacher","parent")]+[("halfway","original"),("full","original"),("halfway","full"),("teacher","parent")]
    panels,coverage,files,tails=catalog.summarize(p,d,out,ARMS,pairs,labels=(PANEL,))
    docs=[read(out/f) for f in sorted(files)];groups=sorted(coverage[PANEL]["groups"]);strata={}
    for a,b in pairs:
        subset_rows={g:[study.artist(row,a,b) for row in docs if row["item"]["root"]==g] for g in groups}
        strata[a+"_vs_"+b]={g:{k:stats.interval({g:[q[k] for q in rows if q[k] is not None]},p["seed"],False)
                                for k in ("vocals","other","four_stems")} for g,rows in subset_rows.items()}
    tests,preference=decisions(panels[PANEL],strata,coverage[PANEL]);passed={k:all(v.values()) for k,v in tests.items()}
    save(out/"result.json",dict(plan_sha256=d,selection_sha256=p["prospective_panel"]["sha256"],endpoint_sha256=sha(out/"endpoint.json"),
        panels=panels,by_reference_level=strata,coverage=coverage,files=files,vocal_tails=tails,criteria=tests,qualified_arms=passed,
        prefer_halfway=preference,qualifies=any(passed.values()),optimizer_updates=0))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("stage",choices=("prepare","replay","score","report","export"))
    for k in ("plan","output"):ap.add_argument("--"+k,type=Path,required=True)
    ap.add_argument("--sha256",required=True);ap.add_argument("--arm",choices=ARMS);ap.add_argument("--onnx",type=Path)
    a=ap.parse_args();p=read(a.plan);sel=p["prospective_panel"]
    if (sha(a.plan)!=a.sha256 or sha(sel["path"])!=sel["sha256"] or read(sel["path"])["songs"]!=p["assessments"][PANEL]["songs"]
            or p["optimizer_updates"]!=0 or p["score_device"]!="cuda" or (a.arm is not None)!=(a.stage=="export") or (a.onnx is not None)!=(a.stage=="export")
            or any(sha(f)!=h for f,h in (p["source_bindings"]|p["input_bindings"]).items())):
        raise ValueError("Changed prospective selection, stage, or frozen inputs")
    source(p);allowed(p);out=a.output;out.mkdir(parents=True,exist_ok=True)
    if a.stage=="report":report(p,a.sha256,out);return
    if a.stage=="export":
        from .band_export import export_fp32
        peers=fader_null.peer_models(systems(p,"cpu"));h=read(out/"endpoint.json")["checkpoint_sha256"]
        models=load(p,a.sha256,peers,out/"midpoint.pt",h)
        meta=export_fp32(models[a.arm],a.onnx);save(a.onnx.with_suffix(".json"),meta);return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("The registered CUDA interpolation or scoring device is unavailable")
    configure(p["seed"],"cuda")
    if runtime("cuda")!=p["training_runtime"]:raise ValueError("Changed CUDA numerical runtime")
    peers=fader_null.peer_models(systems(p,"cuda"))
    if a.stage in ("prepare","replay"):
        with record_lock(out/"fit.lock"):make(p,a.sha256,peers,out,a.stage=="replay")
        return
    device=next(peers.parameters()).device;h=read(out/"endpoint.json")["checkpoint_sha256"];weights=load(p,a.sha256,peers,out/"midpoint.pt",h)
    models={a:("parallel",m) for a,m in weights.items()};knots=settings(p,device)
    catalog.score_panel(p,a.sha256,out,PANEL,device,
                        lambda w,t,s:trained.measured(peers,w,t,s,device,p["teacher_gain"],models,knots))


if __name__=="__main__":main()
