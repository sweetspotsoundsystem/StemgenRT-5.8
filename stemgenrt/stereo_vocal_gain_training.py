"""Fit both stereo correction axes on CUDA and evaluate the locked native early caller."""
import argparse
import os
from pathlib import Path

import torch

from . import checkpoint, fader_null, instrument_vocal_training as scoring, stereo_vocal_correction_gain as model
from . import stereo_wiener_training as study, vocal_band_training as bands, vocal_correction_shrinkage as shrink
from .bandwise_drum_blend import teacher_gain
from .joint_residual_training import check_track,read_audio
from .joint_teacher_training import configure,runtime
from .peer_readout_training import allowed,read,record_lock,save,sha
from .vocal_symmetry_training import systems


def measure(peers,mix,truth,start,device,gain,donor,choices):
    leaves,outputs,cert=model.signals(peers,mix,device,gain,donor,choices)
    rows=scoring.score_signals(leaves,mix,truth,start,device,vocal_outputs=outputs)
    for i,row in enumerate(rows):row.update(bounds={a:v[i].tolist() for a,v in cert.items()},verified_hops=(mix.shape[-1]+127)//128)
    return rows


def select(docs,arm,device):
    if torch.device(device).type!="cuda" or arm not in model.ARMS:raise ValueError("Calibrate stereo axes on the registered CUDA device")
    pairs=[w for w in model.grid() if arm=="mid_side" or w[0]==w[1]]
    names=[model.label(w) for w in pairs]
    root_names=sorted({d["item"]["root"] for d in docs})
    means={};tails={};corpus={};counts={}
    as_tensor=lambda v:torch.tensor(v,dtype=torch.float64,device=device)
    for stat,view,k in (("vocals",0,0),("other",0,1),("solo",1,0),("mute",2,0)):
        groups={r:[] for r in root_names}
        for doc in docs:
            rows=[clip[view] for clip in doc["rows"]];assert len(rows)==6
            support=sum(v["signal"][k] if view==0 else v["mix_energy"] for v in rows)
            if support<=2e-5*sum(v["frames"] for v in rows):continue
            ref=as_tensor([v["errors"][model.label((.75,.75))][k] for v in rows]).sum().clamp_min(1e-24)
            errs=as_tensor([[v["errors"][n][k] for n in names] for v in rows]).sum(0).clamp_min(1e-24)
            groups[doc["item"]["root"]].append(10*torch.log10(ref/errs))
        if len(groups)!=2 or not all(groups.values()):raise ValueError("Missing stereo calibration support")
        data={k:torch.stack(v) for k,v in groups.items()}
        corpus[stat]={k:t.mean(0) for k,t in data.items()};counts[stat]={k:len(t) for k,t in data.items()}
        means[stat]=torch.stack(list(corpus[stat].values())).mean(0)
        tails[stat]=torch.quantile(torch.cat(list(data.values())),.1,dim=0)
    ok=(tails["vocals"]>=-.025)&(means["solo"]>=-.025)&(means["mute"]>=-.025)
    for v in corpus["vocals"].values():ok &= v>=-.005
    obj=means["other"]
    if not ok[0] or pairs[0]!=(.75,.75) or abs(obj[0].item())>1e-10 or not obj.isfinite().all():
        raise ValueError("The existing 0.75 caller did not reproduce its calibration baseline")
    w=pairs[int(obj.masked_fill(~ok,-torch.inf).argmax())]
    return w,dict(grid=pairs,admissible=ok.tolist(),objective=obj.tolist(),means={k:v.tolist() for k,v in means.items()},
                  tenth={k:v.tolist() for k,v in tails.items()},corpora={k:{r:v.tolist() for r,v in t.items()} for k,t in corpus.items()},artists=counts)


@torch.inference_mode()
def fit(p,digest,out,children,replay):
    peers=fader_null.peer_models(children);device=next(peers.parameters()).device
    if device.type!="cuda":raise RuntimeError("The stereo readout must be fit on CUDA")
    donor=shrink.source(model.previous(p),peers);gain=teacher_gain(p,device)
    grid={model.label(w):w for w in model.grid()};root=out/"artists";root.mkdir(exist_ok=True)
    seen=set();docs=[];files={}
    def one(v):
        t=children[0][v["id"]];check_track(t,v)
        media=read_audio(t,v["offset"],p|{"scored_samples":65536},seen)
        w,t=bands.views(media)
        records=measure(peers,w,t,p["warmup_samples"],device,gain,donor,grid)
        return [dict(frames=x["frames"],signal=x["signal"][2:],mix_energy=x["mix_energy"],errors={k:v[2:] for k,v in x["errors"].items()},
                     worst_bound=max(max(a[2]) for a in x["bounds"].values())) for x in records]
    for i,item in enumerate(p["fit"]):
        allowed(p);f=root/f"{i:03}.json";ident=dict(item=item,plan_sha256=digest,device=str(device))
        with record_lock(f.with_suffix(".lock")):
            if not f.exists():
                if replay:raise ValueError("Missing original stereo calibration surface")
                save(f,ident|dict(rows=[one(v) for v in item["clips"]]))
            doc=read(f)
            if any(doc[k]!=v for k,v in ident.items()):raise ValueError("Changed stereo calibration artist")
            if replay and i==0 and one(item["clips"][0])!=doc["rows"][0]:raise ValueError("Physical calibration replay differs")
            files[f.name]=sha(f);docs.append(doc)
        if not replay:print("Stereo gain surface",i+1,item["artist"],flush=True)
    selected={};surfaces={}
    for a in model.ARMS:
        w,surfaces[a]=select(docs,a,device);surfaces[a]["grid"]=[list(v) for v in surfaces[a]["grid"]]
        selected[a]=torch.tensor(w,dtype=torch.float64,device=device)
    path=out/"stereo.pt";sig=checkpoint.state_sha256(selected);values={a:v.tolist() for a,v in selected.items()}
    if replay or path.exists():
        restored=model.load(p,path,sha(path),digest)
        if values!={k:list(v) for k,v in restored.items()} or torch.load(path,map_location="cpu",weights_only=True)["files"]!=files:
            raise ValueError("Changed calibrated stereo weights")
    else:
        checkpoint._atomic_save(path,dict(schema=model.SCHEMA,device=str(device),plan_sha256=digest,early_source=p["early_source"],
            peers=p["peers"],weights={k:v.cpu() for k,v in selected.items()},weights_sha256=sig,files=files))
    ep=out/"endpoint.json";doc=dict(plan_sha256=digest,device=str(device),checkpoint_sha256=sha(path),files=files,surfaces=surfaces,weights=values)
    if replay:
        if read(ep)!=doc:raise ValueError("Recovered stereo gain decision differs")
        save(out/"recovery-verification.json",dict(plan_sha256=digest,endpoint_sha256=sha(ep),device=str(device),weights_exact=True,first_render_exact=True))
    else:save(ep,doc)
    print("Calibrated stereo gains",values,flush=True)


def assess(p,digest,out,children,panel):
    peers=fader_null.peer_models(children);device=next(peers.parameters()).device;ep=read(out/"endpoint.json")
    donor=shrink.source(model.previous(p),peers);choices=model.load(p,out/"stereo.pt",ep["checkpoint_sha256"],digest)
    choices[model.BASE]=(.75,.75)
    scoring.score_panel(p,digest,out,children,panel,device,lambda w,t,s:measure(peers,w,t,s,device,p["teacher_gain"],donor,choices),
                        interventions=study.views,kinds=study.KINDS)


def report(p,digest,out):
    arms=(*model.ARMS,model.BASE)
    pairs=[(a,b) for a in arms for b in ("parent","teacher")]+[(a,model.BASE) for a in model.ARMS]+[("mid_side","tied"),("teacher","parent")]
    panels,files,coverage,cert=study.summarize_results(p,digest,out,arms,pairs)
    checks={}
    for a in model.ARMS:
        t=panels["transfer"][a+"_vs_"+model.BASE];dev=panels["development"][a+"_vs_"+model.BASE]["four_stems"]["mean"]
        ge=lambda d,k,v:d[k]["mean"] is not None and d[k]["mean"]>=v
        checks[a]=dict(other=ge(t,"other",.008) and t["other"]["ci975"][0]>0,
                       vocals=ge(t,"vocals",-.002) and t["vocals"]["ci95"][0]>=-.012,
                       four=ge(t,"four_stems",.002),development=dev is not None and dev>=0,interventions=all(ge(t,k,-.05) for k in study.KINDS[1:]),
                       frozen_stems=all(t[k]["mean"]==0 for k in ("drums","bass")),per_hop_bounds=True)
        if a=="mid_side":
            tied=panels["transfer"]["mid_side_vs_tied"]
            checks[a]["matched_tied"]=ge(tied,"four_stems",.001) and ge(tied,"vocals",-.003)
    passed={a:all(v.values()) for a,v in checks.items()}
    save(out/"result.json",dict(plan_sha256=digest,endpoint_sha256=sha(out/"endpoint.json"),fit_device="cuda:0",panels=panels,
         files=files,coverage=coverage,certificates=cert,criteria=checks,qualified_arms=passed,qualifies=any(passed.values())))
    print("Assessed stereo corrections",passed,flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("stage",choices=("fit","replay","score","report"))
    ap.add_argument("--plan",required=True,type=Path);ap.add_argument("--output",required=True,type=Path)
    ap.add_argument("--sha256",required=True);ap.add_argument("--panel",choices=("development","transfer"))
    a=ap.parse_args();p=read(a.plan)
    if (sha(a.plan)!=a.sha256 or p["schema"]!=model.SCHEMA or p["fit_device"]!="cuda" or p["fit"]!=read(p["addresses"]["path"])["fit"]
            or tuple(p["objective"]["grid"])!=model.GRID or (a.stage=="score")!=(a.panel is not None)
            or any(sha(f)!=v for f,v in (p["source_bindings"]|p["input_bindings"]).items())):
        raise ValueError("Changed stereo gain training plan or inputs")
    allowed(p);a.output.mkdir(parents=True,exist_ok=True);model.previous(p)
    if a.stage=="report":report(p,a.sha256,a.output);return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("Registered CUDA gain fitting device is unavailable")
    configure(p["seed"],"cuda")
    if runtime("cuda")!=p["training_runtime"] or teacher_gain(p,"cuda")!=p["teacher_gain"]:raise ValueError("Changed stereo readout CUDA runtime")
    children=systems(p,"cuda")
    if a.stage=="score":assess(p,a.sha256,a.output,children,a.panel)
    else:
        with record_lock(a.output/"fit.lock"):fit(p,a.sha256,a.output,children,a.stage=="replay")


if __name__=="__main__":main()
