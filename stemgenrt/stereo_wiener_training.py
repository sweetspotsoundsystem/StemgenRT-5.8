"""Compare scalar and stereo covariance Wiener refinements on artist-disjoint recordings."""
import argparse
import math
import os
from pathlib import Path

import numpy as np
import torch

from . import checkpoint, fader_null, instrument_vocal_training as scoring, stereo_wiener as model
from .bandwise_drum_blend import teacher_gain
from .joint_residual_training import check_track, read_audio
from .joint_teacher_training import configure,runtime
from .peer_readout_training import allowed,read,record_lock,save,sha
from .vocal_symmetry_training import systems

LEAVES=fader_null.SOURCES[:3]
KINDS=("ordinary",*(name+"_"+cond for name in LEAVES for cond in ("solo","absent")))


def views(media,guards):
    mix=[media["mixture"]];refs={k:[media[k]] for k in fader_null.SOURCES}
    if guards:
        for name in LEAVES:
            stem=media[name];mix.extend((stem,media["mixture"]-stem))
            for k in refs:
                v=media[k];z=torch.zeros_like(v)
                refs[k].extend((v,z) if k==name else (z,v))
    return torch.stack(mix),{k:torch.stack(v) for k,v in refs.items()}


@torch.inference_mode()
def measure(peers,mix,truth,start,gain,device,choices):
    n=len(mix)
    zeros=lambda *shape:torch.zeros(*shape,device=device,dtype=torch.float64)
    signal=zeros(n,4);mass=zeros(n)
    err={k:zeros(n,4) for k in ("parent","teacher",*choices)}
    closures={k:zeros(n) for k in err}
    maxima={k:zeros(n,3,2) for k in choices}
    for at,m,first,base,deltas in model.blocks(peers,mix,device,gain):
        skip=max(0,start-at);end=at+m.shape[-1]
        selected={"parent":model.complete(m,torch.stack((base[:,0],first,base[:,2]),1)),
                  "teacher":model.complete(m,base)}
        for k,(a,x) in choices.items():
            est=model.project(m,base,deltas[a],x)
            maxima[k]=torch.maximum(maxima[k],model.certify(m,base,est))
            selected[k]=model.complete(m,est)
        if end<=start:continue
        refs=torch.stack([truth[k][...,at+skip:end].to(device) for k in fader_null.SOURCES],1).double()
        m=m[...,skip:]
        signal+=refs.square().sum((2,3));mass+=m.double().square().sum((1,2))
        for k,wave in selected.items():
            y=wave[...,skip:].double()
            err[k]+=(y-refs).square().sum((2,3))
            closures[k]=torch.maximum(closures[k],(y.sum(1)-m).abs().amax((1,2)))
    if any(not t.isfinite().all() for t in err.values()) or any(t.max()>2e-6 for t in closures.values()):
        raise ArithmeticError("Invalid Wiener source or mixture closure")
    return [dict(frames=mix.shape[-1]-start,signal=signal[i].tolist(),mix_energy=mass[i].item(),
                 errors={k:t[i].tolist() for k,t in err.items()},closure={k:t[i].item() for k,t in closures.items()},
                 bounds={k:t[i].tolist() for k,t in maxima.items()},verified_hops=(mix.shape[-1]+127)//128) for i in range(n)]


def select(docs,arm,device):
    if torch.device(device).type!="cuda":raise RuntimeError("Fit Wiener strengths on CUDA")
    tensor=lambda vals:torch.tensor(vals,device=device,dtype=torch.float64)
    roots=sorted({x["item"]["root"] for x in docs})
    curves={k:{r:[] for r in roots} for k in fader_null.SOURCES}
    for doc in docs:
        rows=doc["rows"]
        if len(rows)!=8:raise ValueError("Incomplete Wiener fitting artist")
        mass=tensor([x["signal"] for x in rows]).sum(0)
        error=tensor([x["errors"]["teacher"] for x in rows]).sum(0).clamp_min(1e-24)
        fitted=tensor([[x["errors"][f"{arm}_{i}"] for i in range(len(model.STRENGTHS))] for x in rows]).sum(0).clamp_min(1e-24)
        db=10*torch.log10(error[None]/fitted)
        for i,k in enumerate(fader_null.SOURCES):
            if mass[i]>2e-5*sum(x["frames"] for x in rows):curves[k][doc["item"]["root"]].append(db[:,i])
    values={};counts={}
    for k,corpora in curves.items():
        if not all(corpora.values()):raise ValueError("Missing active fit artists in one corpus")
        values[k]=torch.stack([torch.stack(r).mean(0) for r in corpora.values()]).mean(0)
        counts[k]={name:len(rows) for name,rows in corpora.items()}
    objective=torch.stack(list(values.values())).mean(0)
    if not objective.isfinite().all() or objective[0].item()!=0:raise ArithmeticError("Invalid four-source fitting curve")
    return tensor(model.STRENGTHS)[objective.argmax()].cpu(),dict(curves={k:x.tolist() for k,x in values.items()},objective=objective.tolist(),artists=counts)


def collect_fit(p,digest,out,children,replay,device,evaluate):
    folder=out/"artists";folder.mkdir(exist_ok=True);docs=[];files={};seen=set()
    for i,item in enumerate(p["fit"]):
        allowed(p);track=children[0][item["id"]];check_track(track,item);f=folder/f"{i:03}.json"
        if not f.is_file():
            if replay:raise ValueError("Missing Wiener training artist")
            rows=[]
            for crop in item["passages"]:
                allowed(p);at=crop["offset"];mix,refs=views(read_audio(track,at,p,seen),False)
                row,=evaluate(mix,refs,p["warmup_samples"])
                rows.append(dict(offset=at,**row))
            save(f,dict(item=item,plan_sha256=digest,device=str(device),rows=rows))
        doc=read(f)
        if doc["item"]!=item or doc["plan_sha256"]!=digest or doc["device"]!=str(device):raise ValueError("Changed Wiener fitting evidence")
        docs.append(doc);files[f.name]=sha(f);print("Fit",i+1,item["artist"],flush=True)
    return docs,files


def fit(p,digest,out,children,replay):
    peers=fader_null.peer_models(children);device=next(peers.parameters()).device
    if device.type!="cuda":raise RuntimeError("Registered CUDA GPU required")
    gain=teacher_gain(p,device)
    choices={f"{a}_{i}":(a,x) for a in model.ARMS for i,x in enumerate(model.STRENGTHS)}
    docs,files=collect_fit(p,digest,out,children,replay,device,lambda m,r,s:measure(peers,m,r,s,gain,device,choices))
    allowed(p);weights={};fits={}
    for a in model.ARMS:weights[a],fits[a]=select(docs,a,device)
    state=checkpoint.state_sha256(weights);path=out/"spatial.pt"
    if path.exists() or replay:
        before=model.load_weights(p,path,sha(path),digest,device)
        if any(not torch.equal(x.cpu(),weights[k]) for k,x in before.items()):raise ValueError("Recovered Wiener state differs")
    else:
        checkpoint._atomic_save(path,dict(schema=model.SCHEMA,device=str(device),plan_sha256=digest,peers=p["peers"],teacher=p["teacher"],weights=weights,state_sha256=state,files=files))
    ep=out/"endpoint.json";end=dict(plan_sha256=digest,checkpoint_sha256=sha(path),state_sha256=state,device=str(device),
                                    fits=fits,files=files,weights={a:v.item() for a,v in weights.items()})
    if replay:
        if read(ep)!=end:raise ArithmeticError("Wiener fit replay changed")
        save(out/"recovery-verification.json",dict(plan_sha256=digest,endpoint_sha256=sha(ep),device=str(device),identical_coefficients=True))
    else:save(ep,end)
    print("Fitted Wiener strengths",end["weights"],flush=True)


def assess(p,digest,out,children,label):
    peers=fader_null.peer_models(children);device=next(peers.parameters()).device
    weights=model.load_weights(p,out/"spatial.pt",read(out/"endpoint.json")["checkpoint_sha256"],digest,device)
    gain=teacher_gain(p,device);choices={a:(a,v.item()) for a,v in weights.items()}
    scoring.score_panel(p,digest,out,children,label,device,lambda m,r,s:measure(peers,m,r,s,gain,device,choices),interventions=views,kinds=KINDS)


def artist(doc,arm,ref):
    w=doc["song"];db=lambda a,b:10*math.log10(max(a,1e-24)/max(b,1e-24))
    stats={k:db(w["errors"][ref][i],w["errors"][arm][i]) if w["signal"][i]>2e-5*w["frames"] else None for i,k in enumerate(fader_null.SOURCES)}
    stats["four_stems"]=float(np.mean(list(stats.values()))) if None not in stats.values() else None
    for kind in KINDS[1:]:
        col=LEAVES.index(kind.split("_")[0])
        cells=[g[kind] for g in doc["guards"] if g[kind]["mix_energy"]>2e-5*g[kind]["frames"]]
        stats[kind]=db(*(math.fsum(v["errors"][k][col] for v in cells) for k in (ref,arm))) if cells else None
    return stats


def summarize_results(p,digest,out,arms,pairs):
    ep=out/"endpoint.json"
    panels,files,coverage,certificates={},{},{},{}
    for label in ("development","transfer"):
        docs=[];hops=0;upper={a:np.zeros((3,2)) for a in arms}
        for i,item in enumerate(p[label]):
            f=out/label/f"{i:03}.json";row=read(f)
            if row["item"]!=item or row["device"]!="cuda:0" or row["plan_sha256"]!=digest or row["endpoint_sha256"]!=sha(ep):raise ValueError("Changed held Wiener result")
            for measure_ in [row["song"],*(g[k] for g in row["guards"] for k in KINDS[1:])]:
                hops+=measure_["verified_hops"]
                for a in arms:
                    v=np.asarray(measure_["bounds"][a])
                    if v.shape!=(3,2) or not np.all((v>=0)&(v<=model.bounds.FACTOR*(1+1e-14))):raise ArithmeticError("Unverified named-source bound")
                    upper[a]=np.maximum(upper[a],v)
            files[label+"/"+f.name]=sha(f);docs.append(row)
        panels[label]={a+"_vs_"+b:scoring.summarize(docs,a,b,p["seed"],artist_metric=artist) for a,b in pairs}
        coverage[label]=dict(songs=len(docs),frames=sum(v["song"]["frames"] for v in docs))
        certificates[label]=dict(hops_per_arm=hops,worst_energy_ratios={a:v.tolist() for a,v in upper.items()})
    return panels,files,coverage,certificates


def report(p,digest,out):
    ep=out/"endpoint.json";end=read(ep)
    if end["plan_sha256"]!=digest or sha(out/"spatial.pt")!=end["checkpoint_sha256"]:raise ValueError("Unexpected Wiener endpoint")
    pairs=[(a,b) for a in model.ARMS for b in ("parent","teacher")]+[("spatial","power"),("teacher","parent")]
    panels,files,coverage,certificates=summarize_results(p,digest,out,model.ARMS,pairs)
    criteria={}
    for a in model.ARMS:
        q=panels["transfer"][a+"_vs_teacher"];dev=panels["development"][a+"_vs_teacher"]["four_stems"]["mean"]
        def ge(k,t):return q[k]["mean"] is not None and q[k]["mean"]>=t
        criteria[a]=dict(four=ge("four_stems",.045) and q["four_stems"]["ci975"][0]>0,no_source_loss=all(ge(k,-.020) for k in fader_null.SOURCES),
                         two_gains=sum(ge(k,.030) for k in fader_null.SOURCES)>=2,interventions=all(ge(k,-.05) for k in KINDS[1:]),
                         development=dev is not None and dev>=0,per_hop_bounds=True)
    passed={a:all(v.values()) for a,v in criteria.items()}
    save(out/"result.json",dict(plan_sha256=digest,endpoint_sha256=sha(ep),fit_device=end["device"],files=files,
                               panels=panels,coverage=coverage,certificates=certificates,criteria=criteria,qualified_arms=passed,qualifies=any(passed.values())))
    print("Held stereo Wiener comparison",passed,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("fit","replay","score","report"))
    cli.add_argument("--plan",type=Path,required=True)
    cli.add_argument("--sha256",required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--panel",choices=("development","transfer"))
    a=cli.parse_args()
    p=read(a.plan)
    if (sha(a.plan)!=a.sha256 or p["schema"]!=model.SCHEMA or p["fit_device"]!="cuda" or tuple(p["objective"]["arms"])!=model.ARMS
            or (a.stage=="score")!=(a.panel is not None) or any(sha(f)!=h for f,h in (p["source_bindings"]|p["input_bindings"]).items())):
        raise ValueError("Changed stereo Wiener plan or stage")
    allowed(p)
    a.output.mkdir(parents=True,exist_ok=True)
    if a.stage=="report":
        report(p,a.sha256,a.output)
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("Registered stereo Wiener GPU unavailable")
    configure(p["seed"],"cuda")
    if runtime("cuda")!=p["training_runtime"]:
        raise ValueError("Changed stereo Wiener runtime")
    children=systems(p,"cuda")
    if a.stage=="score":
        assess(p,a.sha256,a.output,children,a.panel)
    else:
        with record_lock(a.output/"fit.lock"):
            fit(p,a.sha256,a.output,children,a.stage=="replay")


if __name__=="__main__":
    main()
