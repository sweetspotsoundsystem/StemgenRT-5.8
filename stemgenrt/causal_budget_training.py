"""Fit two forward-only Bass error budgets and compare each with the one-hop projection."""
import argparse
import os
from pathlib import Path

import torch

from . import causal_bass_budget as model, conditioned_bass_confirmation as confirmation, drum_conditioned_bass as cascade
from . import drum_conditioned_report as metrics, fader_null, hopwise_solo_bass as single, hopwise_solo_training as shared
from .joint_teacher_training import configure,runtime
from .peer_readout_training import allowed, read, record_lock, save, sha
from .vocal_symmetry_training import systems


@torch.inference_mode()
def measure(peers,mix,truth,start,gain,settings,device,*,projection=model,controls=None):
    if projection.SCHEMA!=model.SCHEMA or start<0 or start>=mix.shape[-1] or any(start%(w*cascade.HOP) for w in model.HORIZONS.values()):
        raise ValueError("Score the guaranteed interval from a physical error-budget reset")
    b,d,v,dirs=cascade.outputs(peers,mix,device);controls=controls or {}
    names=("parent","teacher",*controls,*settings)
    def zeros(*size):return torch.zeros(*size,device=device,dtype=torch.float64)
    signal=zeros(len(mix),4);mass=zeros(len(mix))
    errors={k:zeros(len(mix),4) for k in names};closure={k:zeros(len(mix)) for k in names}
    carry={k:None for k in settings};bound={k:zeros(len(mix)) for k in settings};usage={k:zeros(len(mix),3) for k in settings}
    for left in range(start,mix.shape[-1],cascade.BLOCK):
        sl=slice(left,left+cascade.BLOCK)
        m,base,dr,vo,delta=(x[...,sl].to(device) for x in (mix,b,d,v,dirs["second_pass"]));move=gain*delta
        target=torch.stack([truth[k][...,sl].to(device) for k in fader_null.SOURCES],1).double()
        signal+=target.square().sum((2,3));mass+=m.double().square().sum((1,2))
        for name in names:
            if name=="parent":bass=base
            elif name=="teacher":bass=base+move
            elif name in controls:
                _,strength=controls[name];bass=single.project(m,base,base+strength*move,0.)
            else:
                arm,strength=settings[name]
                bass,carry[name],stats=model.step(m,base,base+strength*move,model.HORIZONS[arm],carry[name])
                bound[name]=torch.maximum(bound[name],stats["maximum_rounding_fraction"])
                usage[name][:,0]+=stats["credit_used_hops"];usage[name][:,1]+=stats["extra_accepted_hops"];usage[name][:,2]+=stats["hops"]
            outputs=torch.stack((dr,bass,vo,m-((dr+bass)+vo)),1).double()
            errors[name]+=(outputs-target).square().sum((2,3))
            closure[name]=torch.maximum(closure[name],(outputs.sum(1)-m).abs().amax((1,2)))
    if any(v.max().item()>1 for v in bound.values()) or any(v.max().item()>2e-6 for v in closure.values()):
        raise ArithmeticError("Budget-prefix error or physical mixture closure exceeded")
    xs={k:v.tolist() for k,v in errors.items()};cs={k:v.tolist() for k,v in closure.items()}
    bs={k:v.tolist() for k,v in bound.items()};us={k:v.tolist() for k,v in usage.items()}
    return [dict(frames=mix.shape[-1]-start,mix_energy=float(mass[i]),signal=signal[i].tolist(),errors={k:v[i] for k,v in xs.items()},
                 closure={k:v[i] for k,v in cs.items()},maximum_rounding_fraction={k:v[i] for k,v in bs.items()},
                 credit_hops={k:v[i] for k,v in us.items()}) for i in range(len(mix))]


def report(p,digest,out):
    endpoint=out/"endpoint.json";end=read(endpoint)
    if end["plan_sha256"]!=digest or sha(out/"projection.pt")!=end["checkpoint_sha256"]:raise ValueError("Changed budget model")
    pairs=[(k,ref) for k in model.ARMS for ref in ("parent","teacher","strict")]+[("half_second","short"),("strict","parent"),("teacher","parent")]
    panels,intervals,usage,coverage,files={},{},{},{},{}
    for label in ("development","transfer"):
        docs=[]
        for i,item in enumerate(p[label]):
            f=out/label/f"{i:03}.json";doc=read(f)
            if (doc["item"]!=item or doc["device"]!="cuda:0" or doc["plan_sha256"]!=digest
                    or doc["endpoint_sha256"]!=sha(endpoint)):raise ValueError("Incomplete budget evaluation")
            docs.append(doc);files[label+"/"+f.name]=sha(f)
        panels[label]=metrics.cohort(docs,p["seed"],comparisons=pairs);intervals[label]={};usage[label]={}
        roots=sorted({v["item"]["root"] for v in docs})
        for arm in model.ARMS:
            groups={k:[] for k in roots}
            for doc in docs:
                val=metrics.per_artist(doc,arm,"parent")["bass"]
                if val is not None:groups[doc["item"]["root"]].append(val)
            intervals[label][arm]=confirmation.summarize(groups,p["seed"]);usage[label][arm]={}
            for kind in ("ordinary","solo","absent"):
                rows=[c for doc in docs for c in ([doc["song"]] if kind=="ordinary" else [g[kind] for g in doc["guards"]])]
                used,extra,total=(sum(int(row["credit_hops"][arm][i]) for row in rows) for i in range(3))
                usage[label][arm][kind]=dict(credit_used_hops=used,extra_accepted_hops=extra,hops=total,
                    maximum_rounding_fraction=max(row["maximum_rounding_fraction"][arm] for row in rows))
        coverage[label]=dict(songs=len(docs),frames=sum(d["song"]["frames"] for d in docs))
    criteria={}
    for arm in model.ARMS:
        ts=panels["transfer"];base=ts[arm+"_vs_parent"];two=ts[arm+"_vs_teacher"]
        def ge(t,k,x):return t[k]["mean"] is not None and t[k]["mean"]>=x
        criteria[arm]=dict(bass=ge(base,"bass",.10) and intervals["transfer"][arm]["ci975"][0]>0,other=ge(base,"other",0),
            four=ge(base,"four_stems",0),solo=ge(base,"solo",-.0001),absent=ge(base,"absent",-.10),
            retain_bass=ge(two,"bass",-.025),retain_other=ge(two,"other",-.04),beats_strict=ge(ts[arm+"_vs_strict"],"bass",.010),
            development=ge(panels["development"][arm+"_vs_parent"],"bass",0))
    passed={a:all(v.values()) for a,v in criteria.items()}
    save(out/"result.json",dict(plan_sha256=digest,endpoint_sha256=sha(endpoint),fit_device=end["device"],coverage=coverage,
        files=files,panels=panels,intervals=intervals,usage=usage,criteria=criteria,qualified_arms=passed,qualifies=any(passed.values())))
    print("Causal error-budget transfer",passed,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("stage",choices=("fit","replay","score","report"))
    cli.add_argument("--panel",choices=("development","transfer"));cli.add_argument("--plan",type=Path,required=True)
    cli.add_argument("--sha256",required=True);cli.add_argument("--output",type=Path,required=True)
    a=cli.parse_args();p=read(a.plan)
    if (sha(a.plan)!=a.sha256 or p["schema"]!=model.SCHEMA or (a.stage=="score")!=(a.panel is not None)
            or any(sha(f)!=h for f,h in (p["source_bindings"]|p["input_bindings"]).items())):raise ValueError("Changed causal error budget plan")
    allowed(p);a.output.mkdir(parents=True,exist_ok=True)
    if a.stage=="report":report(p,a.sha256,a.output);return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("Registered budget training GPU unavailable")
    configure(p["seed"],"cuda")
    if runtime("cuda")!=p["training_runtime"]:raise ValueError("Changed budget runtime")
    children=systems(p,"cuda")
    if a.stage=="score":shared.assess(p,a.sha256,a.output,children,a.panel,projection=model,measurement=measure)
    else:
        with record_lock(a.output/"fit.lock"):shared.fit(p,a.sha256,a.output,children,a.stage=="replay",projection=model,measurement=measure)


if __name__=="__main__":main()
