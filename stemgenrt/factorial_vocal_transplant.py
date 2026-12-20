"""Cross the recurrent and mask parameters from matched vocal remix fits on held artists."""
import argparse
import copy
import os
from pathlib import Path

import torch

from . import accompaniment_invariant_vocals as joint, bass_mask_pilot as paired, checkpoint, fader_null
from . import parallel_residual_vocals as early, parallel_vocal_regret as scoring, prospective_remix_interpolation as midpoint
from . import remix_vocal_layer_training as layer, shrinkage_catalogues as catalogue, solo_routing_catalogues as stats
from . import stereo_wiener_training as study, vocal_correction_shrinkage as shrink
from .joint_teacher_training import configure,runtime
from .peer_readout_training import allowed, read, record_lock, save, sha
from .vocal_symmetry_training import systems

SCHEMA = "factorial-vocal-transplant-v1"
CANDIDATES = ("recurrent_with_joint_mask","joint_with_original_mask")
ARMS = (*CANDIDATES,"recurrent_only","joint","original")
ORIGIN = "factorial_vocal_transplant"


def source(p):
    if p["schema"]!=SCHEMA or list(ARMS)!=p["objective"]["arms"] or p["optimizer_updates"]!=0:
        raise ValueError("Changed recurrent and mask comparison")
    for k in ("recurrent_source","joint_source"):
        ref=p[k]
        if any(sha(ref[x])!=ref[x+"_sha256"] for x in ("plan","checkpoint","result","native")):
            raise ValueError("A fitted endpoint or its native evidence changed")
        if read(ref["result"])["plan_sha256"]!=ref["plan_sha256"] or read(ref["native"])["plan_sha256"]!=ref["plan_sha256"] or not read(ref["native"])["exact_residual"]:
            raise ValueError("Native endpoint lineage differs")
    rec,ref=p["recurrent_source"],p["joint_source"]
    rp,jp=read(rec["plan"]),read(ref["plan"])
    if (rp["schema"]!=layer.RECIPE.schema or jp["schema"]!=joint.RECIPE.schema or ref!=rp["continued_source"]
            or rec["arm"]!="recurrent_only" or ref["arm"]!="remix_supervision" or rp["schedule"]!=jp["schedule"]
            or any(p[k]!=rp[k] or p[k]!=jp[k] for k in ("peers","teacher","shrinkage","early_source","projected_reference","teacher_gain"))):
        raise ValueError("The factorial endpoints must be trained on the identical remix schedule")
    return rp,jp


def endpoints(p,peers):
    rp,jp=source(p)
    references={}
    for arm,model,recipe,r in (("recurrent_only",layer,rp,p["recurrent_source"]),("joint",joint,jp,p["joint_source"])):
        references[arm]=model.deploy(recipe|{"active_digest":r["plan_sha256"]},peers,r["checkpoint"],r["checkpoint_sha256"],r["arm"])["vocals"]
    references["original"]=shrink.source(joint.previous(jp),peers)
    return references


def families(models,names):
    params={a:midpoint.subset(m,names) for a,m in models.items()}
    recurrence=layer.active_names("recurrent_only",names)
    masks=layer.active_names("mask_only",names)
    old=models["original"].state_dict()
    for arm in ("recurrent_only","joint"):
        state=models[arm].state_dict()
        if any(not torch.equal(w,state[k]) for k,w in old.items() if "vocals."+k not in names):
            raise ValueError("An unregistered model weight changed")
    if any(not torch.equal(params["recurrent_only"][k],params["original"][k]) for k in masks):
        raise ValueError("The recurrent-only model has a changed mask")
    return params,recurrence


def donor_key(arm,recurrent):
    if arm==CANDIDATES[0]:return "recurrent_only" if recurrent else "joint"
    if arm==CANDIDATES[1]:return "joint" if recurrent else "original"
    raise ValueError("Unknown factorial transplant")


@torch.no_grad()
def construct(p,d,peers,out,replay):
    if next(peers.parameters()).device.type!="cuda":
        raise RuntimeError("Experimental assembly requires the registered GPU")
    refs=endpoints(p,peers);names=joint.parameters(peers);parts,rec=families(refs,names)
    weights={a:{k:parts[donor_key(a,k in rec)][k].detach().clone() for k in names} for a in CANDIDATES}
    sums={a:checkpoint.state_sha256(w) for a,w in weights.items()}
    states={a:checkpoint.state_sha256(m.state_dict()) for a,m in refs.items()}
    f=out/"transplants.pt"
    if replay or f.exists():
        raw=torch.load(f,map_location="cpu",weights_only=True)
        if raw["plan_sha256"]!=d or raw["states"]!=states or raw["state_sha256"]!=sums:
            raise ValueError("CUDA reconstruction differs from the stored transplant")
    else:
        checkpoint._atomic_save(f,dict(schema=SCHEMA,plan_sha256=d,device="cuda:0",states=states,state_sha256=sums,
            parameters={a:{k:v.cpu() for k,v in w.items()} for a,w in weights.items()}))
    models=load(p,d,peers,f,sha(f))
    end=dict(plan_sha256=d,checkpoint_sha256=sha(f),device="cuda:0",optimizer_updates=0,
             states={a:checkpoint.state_sha256(m.state_dict()) for a,m in models.items()},groups={a:sum(names[k].numel() for k in layer.active_names(a,names)) for a in layer.RECIPE.arms})
    if replay:
        if end!=read(out/"endpoint.json"):raise ValueError("Different factorial endpoint or weights")
        save(out/"recovery-verification.json",dict(plan_sha256=d,endpoint_sha256=sha(out/"endpoint.json"),exact_cuda_replay=True,states=end["states"]))
    else:save(out/"endpoint.json",end)


def load(p,d,peers,path,digest):
    if sha(path)!=digest:raise ValueError("Changed transplant checkpoint")
    q=torch.load(path,map_location="cpu",weights_only=True);refs=endpoints(p,peers)
    states={a:checkpoint.state_sha256(m.state_dict()) for a,m in refs.items()}
    if q["schema"]!=SCHEMA or q["plan_sha256"]!=d or q["device"]!="cuda:0" or q["states"]!=states or tuple(q["parameters"])!=CANDIDATES:
        raise ValueError("Fitted sources or registered transplants differ")
    names=joint.parameters(peers);parts,rec=families(refs,names);models=dict(refs)
    for a,values in q["parameters"].items():
        if (tuple(values)!=tuple(names) or checkpoint.state_sha256(values)!=q["state_sha256"][a]
                or any(not torch.equal(parts[donor_key(a,k in rec)][k].detach().cpu(),v) for k,v in values.items())):
            raise ValueError("A transplanted tensor differs from its specified parent")
        child=copy.deepcopy(refs["original"]).eval().requires_grad_(False)
        paired.apply_heads(child,values,parameters=lambda m:midpoint.subset(m,names))
        child.provenance[ORIGIN]=dict(plan_sha256=d,checkpoint_sha256=digest,arm=a,parents=p["peers"],endpoint_states=states)
        models[a]=child
    return {a:models[a] for a in ARMS}


def settings(p,device):
    _,jp=source(p);w=p["shrinkage"]
    return early.load_settings(joint.previous(jp),w["checkpoint"],w["checkpoint_sha256"],device)


def streaming_session(plan_path,d,path,h,arm,graph,graph_sha,*,trace=None):
    if sha(plan_path)!=d or sha(path)!=h or arm not in ARMS or sha(graph)!=graph_sha:raise ValueError("Changed factorial playback identity")
    p=read(plan_path);_,jp=source(p);old=joint.previous(jp)
    if arm=="original":
        if graph_sha!=old["parallel_graphs"]["donor"]["sha256"]:raise ValueError("Wrong original donor")
        return early.ParallelSession.from_plan(p["early_source"]["plan"],p["early_source"]["plan_sha256"],trace=trace)
    if arm in ("recurrent_only","joint"):
        r=p["recurrent_source"] if arm=="recurrent_only" else p["joint_source"]
        model=layer if arm=="recurrent_only" else joint
        return model.streaming_session(r["plan"],r["plan_sha256"],r["checkpoint"],r["checkpoint_sha256"],r["arm"],graph,graph_sha,trace=trace)
    q=torch.load(path,map_location="cpu",weights_only=True)
    if q["schema"]!=SCHEMA or q["plan_sha256"]!=d or q["state_sha256"][arm]!=checkpoint.state_sha256(q["parameters"][arm]):
        raise ValueError("Changed deployed transplant weights")
    graphs=old["parallel_graphs"]|{"donor":{"path":str(graph),"sha256":graph_sha}}
    origin=dict(plan_sha256=d,checkpoint_sha256=h,arm=arm,endpoint_states=q["states"])
    return early.ParallelSession.from_graphs(graphs,p["teacher_gain"],settings(p,"cpu"),ORIGIN,origin,trace=trace)


def criteria(table,arm):
    q=table[arm+"_vs_joint"];r=table[arm+"_vs_recurrent_only"];old=table[arm+"_vs_original"]
    def ge(t,k,v):return t[k]["mean"] is not None and t[k]["mean"]>=v
    low=q["vocals"]["by_stratum"].get("lower_vocal_level")
    return dict(coverage=all(q["vocals"]["artists"].get(k,0)>=24 for k in ("lower_vocal_level","higher_vocal_level")),
        joint_vocals=ge(q,"vocals",.004) and q["vocals"]["ci975"][0]>0,joint_other=ge(q,"other",-.006),
        joint_four=ge(q,"four_stems",0) and q["four_stems"]["ci95"][0]>=-.002,lower_vocals=low is not None and low>=-.005,
        recurrent_other=ge(r,"other",.003),recurrent_vocals=ge(r,"vocals",-.002),recurrent_four=ge(r,"four_stems",.001) and r["four_stems"]["ci95"][0]>0,
        original_other=ge(old,"other",.025) and old["other"]["ci95"][0]>0,original_four=ge(old,"four_stems",.006) and old["four_stems"]["ci95"][0]>0,
        guards=all(q[k]["mean"] is None or ge(q,k,-.05) for k in study.KINDS[1:]),stems=q["drums"]["mean"]==q["bass"]["mean"]==0,per_hop_bounds=True)


def report(p,d,out):
    pairs=[(a,b) for a in ARMS for b in ("parent","teacher")]
    pairs.extend((a,b) for a in CANDIDATES for b in ("original","joint","recurrent_only"))
    pairs.extend([("joint","original"),("recurrent_only","original"),("recurrent_only","joint"),
                  ("joint",CANDIDATES[1]),(CANDIDATES[0],CANDIDATES[1]),("teacher","parent")])
    panels,coverage,files,tails=catalogue.summarize(p,d,out,ARMS,pairs,labels=("commercial",))
    rows=[read(out/f) for f in sorted(files)]
    measures=[(x["item"]["root"],study.artist(x,CANDIDATES[0],"recurrent_only"),study.artist(x,"joint",CANDIDATES[1])) for x in rows]
    interaction={k:stats.interval({g:[left[k]-right[k] for tag,left,right in measures if tag==g and left[k] is not None and right[k] is not None]
                                  for g in sorted(coverage["commercial"]["groups"])},p["seed"],False) for k in ("vocals","other","four_stems")}
    tests={a:criteria(panels["commercial"],a) for a in CANDIDATES};qualified={a:all(t.values()) for a,t in tests.items()}
    save(out/"result.json",dict(plan_sha256=d,endpoint_sha256=sha(out/"endpoint.json"),files=files,coverage=coverage,panels=panels,vocal_tails=tails,
                                interaction=interaction,criteria=tests,qualified_arms=qualified,qualifies=any(qualified.values()),optimizer_updates=0))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("stage",choices=("prepare","replay","score","report","export"))
    for k in ("plan","output"):ap.add_argument("--"+k,type=Path,required=True)
    ap.add_argument("--sha256",required=True);ap.add_argument("--arm",choices=ARMS);ap.add_argument("--onnx",type=Path)
    a=ap.parse_args();p=read(a.plan);selected=p["commercial_held"]
    if (sha(a.plan)!=a.sha256 or sha(selected["path"])!=selected["sha256"] or p["assessments"]["commercial"]["songs"]!=read(selected["path"])["songs"]
            or p["score_device"]!="cuda" or (a.arm is not None)!=(a.stage=="export") or (a.onnx is not None)!=(a.stage=="export")
            or any(sha(f)!=v for f,v in (p["source_bindings"]|p["input_bindings"]).items())):
        raise ValueError("Changed factorial assessment inputs or stage")
    allowed(p);source(p);out=a.output;out.mkdir(exist_ok=True,parents=True)
    if a.stage=="report":report(p,a.sha256,out);return
    if a.stage=="export":
        from .band_export import export_fp32
        peers=fader_null.peer_models(systems(p,"cpu"));h=read(out/"endpoint.json")["checkpoint_sha256"]
        model=load(p,a.sha256,peers,out/"transplants.pt",h)[a.arm];save(a.onnx.with_suffix(".json"),export_fp32(model,a.onnx));return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("The registered factorial GPU is unavailable")
    configure(p["seed"],"cuda")
    if runtime("cuda")!=p["training_runtime"]:raise ValueError("Changed CUDA runtime")
    peers=fader_null.peer_models(systems(p,"cuda"))
    if a.stage in ("prepare","replay"):
        with record_lock(out/"fit.lock"):construct(p,a.sha256,peers,out,a.stage=="replay")
        return
    device=next(peers.parameters()).device;h=read(out/"endpoint.json")["checkpoint_sha256"];models=load(p,a.sha256,peers,out/"transplants.pt",h)
    donors={a:("parallel",m) for a,m in models.items()};knots=settings(p,device)
    catalogue.score_panel(p,a.sha256,out,"commercial",device,lambda w,t,s:scoring.measured(peers,w,t,s,device,p["teacher_gain"],donors,knots))


if __name__=="__main__":main()
