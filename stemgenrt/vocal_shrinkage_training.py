"""GPU calibration and full-song assessment of post-projection vocal gain."""
import argparse
import os
from pathlib import Path

import numpy as np
import torch

from . import checkpoint, fader_null, instrument_vocal_training as scoring, stereo_wiener_training as study
from . import vocal_band_training, vocal_correction_shrinkage as model
from .bandwise_drum_blend import teacher_gain
from .joint_residual_training import check_track, read_audio
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, record_lock, save, sha
from .vocal_symmetry_training import systems


def measure(peers,mix,truth,start,device,donor,gain,choices,*,frozen=False):
    leaves,outputs,cert=model.signals(peers,mix,device,gain,donor,choices,frozen=frozen)
    rows=scoring.score_signals(leaves,mix,truth,start,device,vocal_outputs=outputs)
    for i,row in enumerate(rows):
        row.update(bounds={k:v[i].tolist() for k,v in cert.items()},verified_hops=(mix.shape[-1]+127)//128)
    return rows


def select(docs,arm,device):
    if torch.device(device).type!="cuda":raise RuntimeError("Fit vocal shrinkage only on CUDA")
    if arm not in model.ARMS:raise ValueError("Unknown shrinkage model")
    candidates=[x for x in model.grid() if arm=="vocal_activity" or len(set(x))==1]
    keys=[model.name(x) for x in candidates]
    roots=sorted({d["item"]["root"] for d in docs})
    stats={};by_root={};tail={};counts={}
    def make(x):return torch.tensor(x,device=device,dtype=torch.float64)
    for label,view,col in (("vocals",0,0),("other",0,1),("solo",1,0),("mute",2,0)):
        groups={k:[] for k in roots}
        for doc in docs:
            vs=[rows[view] for rows in doc["rows"]]
            if len(vs)!=6:raise ValueError("Missing one of the six disjoint fitting clips")
            energy=sum(v["signal"][col] if view==0 else v["mix_energy"] for v in vs)
            if energy<=2e-5*sum(v["frames"] for v in vs):continue
            ref=make([v["errors"]["teacher"][col] for v in vs]).sum().clamp_min(1e-24)
            errs=make([[v["errors"][k][col] for k in keys] for v in vs]).sum(0).clamp_min(1e-24)
            groups[doc["item"]["root"]].append(10*torch.log10(ref/errs))
        if len(roots)!=2 or not all(groups.values()):raise ValueError("Missing calibration corpus or vocal support")
        matrices={k:torch.stack(v) for k,v in groups.items()}
        by_root[label]={k:v.mean(0) for k,v in matrices.items()}
        stats[label]=torch.stack(list(by_root[label].values())).mean(0)
        tail[label]=torch.quantile(torch.cat(list(matrices.values())),.1,dim=0)
        counts[label]={k:len(v) for k,v in matrices.items()}
    ok=(tail["vocals"]>=-.040)&(stats["solo"]>=-.025)&(stats["mute"]>=-.025)
    for values in by_root["vocals"].values():ok&=values>=-.005
    objective=stats["other"]
    if not ok[0] or abs(float(objective[0]))>1e-10 or not objective.isfinite().all():
        raise ArithmeticError("The zero post-gain failed its exact baseline check")
    choice=int(objective.masked_fill(~ok,-torch.inf).argmax())
    return candidates[choice],dict(grid=[list(x) for x in candidates],objective=objective.tolist(),admissible=ok.tolist(),
                                 tenth={k:v.tolist() for k,v in tail.items()},means={k:v.tolist() for k,v in stats.items()},
                                 by_root={k:{r:a.tolist() for r,a in v.items()} for k,v in by_root.items()},artists=counts)


@torch.inference_mode()
def fit(p,digest,out,children,replay):
    peers=fader_null.peer_models(children);device=next(peers.parameters()).device
    if device.type!="cuda":raise RuntimeError("Vocal gain calibration requires the registered GPU")
    donor=model.source(p,peers);gain=teacher_gain(p,device)
    choices={model.name(x):torch.tensor(x,dtype=torch.float64,device=device) for x in model.grid()}
    root=out/"artists";root.mkdir(exist_ok=True);seen=set();files={};docs=[]
    def one(address):
        track=children[0][address["id"]];check_track(track,address)
        media=read_audio(track,address["offset"],p|{"scored_samples":65536},seen)
        w,ref=vocal_band_training.views(media)
        records=measure(peers,w,ref,p["warmup_samples"],device,donor,gain,choices)
        return [dict(frames=r["frames"],signal=r["signal"][2:],mix_energy=r["mix_energy"],
                     errors={k:v[2:] for k,v in r["errors"].items()},worst_vocal_ratio=max(max(v[2]) for v in r["bounds"].values()),
                     verified_hops=r["verified_hops"]) for r in records]
    for i,item in enumerate(p["fit"]):
        allowed(p);f=root/f"{i:03}.json";ident=dict(item=item,device=str(device),plan_sha256=digest)
        with record_lock(f.with_suffix(".lock")):
            if not f.exists():
                if replay:raise ValueError("Missing calibration recording")
                save(f,ident|dict(rows=[one(a) for a in item["clips"]]))
            doc=read(f)
            if any(doc[k]!=v for k,v in ident.items()):raise ValueError("Changed shrinkage calibration artist")
            if replay and i==0 and one(item["clips"][0])!=doc["rows"][0]:raise ArithmeticError("Physical shrinkage surface failed exact replay")
            files[f.name]=sha(f);docs.append(doc)
        if not replay:print("Calibrated post-projection gain",i+1,item["artist"],flush=True)
    fits={};weights={}
    for arm in model.ARMS:
        chosen,fits[arm]=select(docs,arm,device)
        weights[arm]=torch.tensor(chosen,dtype=torch.float64,device=device)
    path=out/"shrinkage.pt";signature=checkpoint.state_sha256(weights)
    if path.exists() or replay:
        stored=model.load(p,path,sha(path),digest,device)
        if not all(torch.equal(stored[k],v) for k,v in weights.items()) or torch.load(path,map_location="cpu",weights_only=True)["files"]!=files:
            raise ValueError("Different vocal gain recovery state")
    else:
        checkpoint._atomic_save(path,dict(schema=model.SCHEMA,device=str(device),plan_sha256=digest,source=p["projected_reference"],
                                weights={k:v.cpu() for k,v in weights.items()},weights_sha256=signature,peers=p["peers"],teacher=p["teacher"],files=files))
    ep=out/"endpoint.json";end=dict(plan_sha256=digest,device=str(device),checkpoint_sha256=sha(path),files=files,fits=fits,
                                    weights={k:v.tolist() for k,v in weights.items()},weights_sha256=signature)
    if replay:
        if end!=read(ep):raise ArithmeticError("Restored gain surface differs")
        save(out/"recovery-verification.json",dict(plan_sha256=digest,endpoint_sha256=sha(ep),first_render_exact=True,weights_exact=True,device=str(device)))
    else:save(ep,end)
    print("Selected shrinkage curves",end["weights"],flush=True)


def assess(p,digest,out,children,label):
    base=fader_null.peer_models(children);device=next(base.parameters()).device
    end=read(out/"endpoint.json");w=model.load(p,out/"shrinkage.pt",end["checkpoint_sha256"],digest,device);donor=model.source(p,base)
    scoring.score_panel(p,digest,out,children,label,device,lambda m,r,s:measure(base,m,r,s,device,donor,p["teacher_gain"],w,frozen=True),
                        interventions=study.views,kinds=study.KINDS)


def report(p,digest,out):
    ep=out/"endpoint.json";end=read(ep)
    if end["plan_sha256"]!=digest or end["checkpoint_sha256"]!=sha(out/"shrinkage.pt"):raise ValueError("Changed calibration endpoint")
    arms=(*model.ARMS,model.FULL,model.FROZEN)
    pairs=[(a,b) for a in arms for b in ("parent","teacher")]
    pairs.extend((a,b) for a in model.ARMS for b in (model.FULL,model.FROZEN));pairs.extend([("vocal_activity","constant"),("teacher","parent")])
    panels,files,coverage,cert=study.summarize_results(p,digest,out,arms,pairs)
    tails={}
    for label in ("development","transfer"):
        docs=[read(out/label/f"{i:03}.json") for i in range(len(p[label]))];tails[label]={}
        for arm in arms:
            rows=[(v["item"]["root"],study.artist(v,arm,"teacher")["vocals"]) for v in docs]
            tails[label][arm]={}
            for group in ("pooled",*sorted({x[0] for x in rows})):
                vals=[v for k,v in rows if (group=="pooled" or k==group) and v is not None]
                tails[label][arm][group]=dict(artists=len(vals),mean=float(np.mean(vals)) if vals else None,
                                            tenth=float(np.quantile(vals,.1)) if vals else None)
    crit={}
    for arm in model.ARMS:
        t=panels["transfer"][arm+"_vs_teacher"];low=tails["transfer"][arm]["pooled"]["tenth"]
        full=tails["transfer"][model.FULL]["pooled"]["tenth"];dev=panels["development"][arm+"_vs_teacher"]["other"]["mean"]
        ge=lambda k,v:t[k]["mean"] is not None and t[k]["mean"]>=v
        crit[arm]=dict(other=ge("other",.040) and t["other"]["ci95"][0]>0,four=ge("four_stems",.010),
                       vocals=ge("vocals",.005) and t["vocals"]["ci95"][0]>=-.015,
                       vocal_tail=low is not None and full is not None and low>=-.035 and low-full>=.010,
                       development=dev is not None and dev>=0,interventions=all(ge(k,-.05) for k in study.KINDS[1:]),
                       drums_bass_exact=all(t[k]["mean"]==0 for k in ("drums","bass")),per_hop_bounds=True)
    passes={a:all(v.values()) for a,v in crit.items()}
    save(out/"result.json",dict(plan_sha256=digest,endpoint_sha256=sha(ep),fit_device=end["device"],panels=panels,files=files,
                               coverage=coverage,certificates=cert,vocal_tails=tails,criteria=crit,qualified_arms=passes,qualifies=any(passes.values())))
    print("Post-projection vocal shrinkage",passes,flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("stage",choices=("fit","replay","score","report","export"))
    ap.add_argument("--panel",choices=("development","transfer"));ap.add_argument("--arm",choices=model.ARMS);ap.add_argument("--onnx",type=Path)
    ap.add_argument("--plan",required=True,type=Path);ap.add_argument("--sha256",required=True);ap.add_argument("--output",required=True,type=Path)
    a=ap.parse_args();p=read(a.plan)
    if (sha(a.plan)!=a.sha256 or p["schema"]!=model.SCHEMA or p["fit_device"]!="cuda" or p["fit"]!=read(p["addresses"]["path"])["fit"]
            or tuple(p["objective"]["grid"])!=model.GRID or p["objective"]["window_hops"]!=model.WINDOW
            or (a.panel is not None)!=(a.stage=="score") or (a.arm is not None)!=(a.stage=="export") or (a.onnx is not None)!=(a.stage=="export")
            or any(sha(f)!=v for f,v in (p["source_bindings"]|p["input_bindings"]).items())):
        raise ValueError("Changed vocal shrinkage sources or stage")
    allowed(p);a.output.mkdir(exist_ok=True,parents=True)
    if a.stage=="report":report(p,a.sha256,a.output);return
    if a.stage=="export":
        from .band_export import export_fp32
        end=read(a.output/"endpoint.json");model.load(p,a.output/"shrinkage.pt",end["checkpoint_sha256"],a.sha256,"cpu")
        donor=model.source(p,fader_null.peer_models(systems(p,"cpu")));meta=export_fp32(donor,a.onnx)
        save(a.onnx.with_suffix(".json"),meta);return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("Registered vocal shrinkage CUDA device unavailable")
    configure(p["seed"],"cuda")
    if runtime("cuda")!=p["training_runtime"] or p["teacher_gain"]!=teacher_gain(p,"cuda"):raise ValueError("Changed training runtime")
    children=systems(p,"cuda")
    if a.stage=="score":assess(p,a.sha256,a.output,children,a.panel)
    else:
        with record_lock(a.output/"fit.lock"):fit(p,a.sha256,a.output,children,a.stage=="replay")


if __name__=="__main__":main()
