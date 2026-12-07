"""CUDA-calibrate a recurrent/mask parameter grid using disjoint physical audio intervals."""
import argparse
import os
from pathlib import Path

import torch

from . import bass_recurrent_mask_interpolation as model,checkpoint,fader_null
from . import instrument_vocal_training as scoring,shared_bass_evaluation as eval_native,shared_bass_training as learned
from . import stereo_wiener_training as study
from .bandwise_drum_blend import teacher_gain
from .joint_residual_training import check_track,read_audio
from .joint_teacher_training import configure,runtime
from .peer_readout_training import allowed,read,record_lock,save,sha
from .vocal_symmetry_training import systems

METRICS=("bass","other","bass_solo","bass_absent")


def views(media):
    mix,bass=media["mixture"],media["bass"]
    w=torch.stack((mix,bass,mix-bass))
    references={}
    for k in fader_null.SOURCES:
        v=media[k];z=torch.zeros_like(v)
        references[k]=torch.stack((v,v,z)) if k=="bass" else torch.stack((v,z,v))
    return w,references


def select(docs,arm,device):
    if torch.device(device).type!="cuda":raise RuntimeError("Fit the native parameter surface on CUDA")
    candidates=[s for s in model.controls() if arm=="separate" or s[0]==s[1]]
    if arm not in model.ARMS:raise ValueError("Unknown scaling rule")
    roots=sorted({d["item"]["root"] for d in docs})
    groups={k:{r:[] for r in roots} for k in METRICS}
    def make(x):return torch.tensor(x,dtype=torch.float64,device=device)
    for doc in docs:
        rows=doc["rows"]
        if len(rows)!=4:raise ValueError("Missing disjoint calibration passages")
        for k,kind,index in (("bass",0,1),("other",0,3),("bass_solo",1,1),("bass_absent",2,1)):
            selected=[v[kind] for v in rows]
            active=sum(v["signal"][index] if kind==0 else v["mix_energy"] for v in selected)
            if active<=2e-5*sum(v["frames"] for v in selected):continue
            e=make([v["errors"]["teacher"][index] for v in selected]).sum().clamp_min(1e-24)
            c=make([[v["errors"][model.name(s)][index] for s in candidates] for v in selected]).sum(0).clamp_min(1e-24)
            groups[k][doc["item"]["root"]].append(10*torch.log10(e/c))
    curves={};lower={};counts={}
    for k,ranges in groups.items():
        if not all(ranges.values()):raise ValueError("Missing calibration metric in one corpus")
        arrays=[torch.stack(v) for v in ranges.values()]
        curves[k]=torch.stack([v.mean(0) for v in arrays]).mean(0)
        lower[k]=torch.quantile(torch.cat(arrays,0),.1,dim=0)
        counts[k]={r:len(v) for r,v in ranges.items()}
    objective=.7*curves["bass"]+.3*curves["other"]
    feasible=torch.ones_like(objective,dtype=torch.bool)
    for k in ("bass_solo","bass_absent"):feasible&=(curves[k]>=-.050)&(lower[k]>=-.40)
    baseline=candidates.index((0.,0.))
    if not feasible[baseline] or objective[baseline].abs().item()>1e-10 or not objective.isfinite().all():
        raise ArithmeticError("Unverified native baseline or calibration score")
    chosen=int(objective.masked_fill(~feasible,-torch.inf).argmax().item())
    return candidates[chosen],dict(scales=[list(v) for v in candidates],objective=objective.tolist(),admissible=feasible.tolist(),
                                  mean={k:v.tolist() for k,v in curves.items()},lower_decile={k:v.tolist() for k,v in lower.items()},artists=counts)


@torch.inference_mode()
def fit(p,digest,out,children,replay):
    base=fader_null.peer_models(children);device=next(base.parameters()).device
    if device.type!="cuda":raise RuntimeError("Native weight fitting requires CUDA")
    donor=model.source(p,base);control=model.controls()
    heads={model.name(s):model.blend(base,donor,s) for s in control}
    if checkpoint.state_sha256(heads[model.name((0.,0.))].state_dict())!=p["peers"]["bass"] or checkpoint.state_sha256(heads[model.name((1.,1.))].state_dict())!=checkpoint.state_sha256(donor["bass"].state_dict()):
        raise ArithmeticError("The registered native grid lost its original endpoints")
    folder=out/"artists";folder.mkdir(exist_ok=True);docs=[];files={};seen=set();gain=teacher_gain(p,device)
    def row(address):
        track=children[0][address["id"]];check_track(track,address)
        media=read_audio(track,address["offset"],p|{"scored_samples":65536},seen)
        mix,refs=views(media)
        return eval_native.measure(base,heads,mix,refs,p["warmup_samples"],gain,device)
    for i,item in enumerate(p["fit"]):
        allowed(p);f=folder/f"{i:03}.json";identity=dict(plan_sha256=digest,item=item,device=str(device))
        if not f.is_file():
            if replay:raise ValueError("Missing original GPU calibration record")
            save(f,identity|dict(rows=[row(a) for a in item["clips"]]))
        doc=read(f)
        if any(doc[k]!=v for k,v in identity.items()):raise ValueError("Changed native calibration artist")
        if replay and i==0 and row(item["clips"][0])!=doc["rows"][0]:
            raise ArithmeticError("Calibration render did not replay exactly on the GPU")
        files[f.name]=sha(f);docs.append(doc)
        if not replay:print("Calibrated native grid",i+1,item["artist"],flush=True)
    chosen={};fits={};all_weights={};states={}
    names=tuple(learned.parameters(base))
    for arm in model.ARMS:
        scales,diagnostic=select(docs,arm,device)
        chosen[arm]=list(scales);fits[arm]=diagnostic;net=heads[model.name(scales)]
        params=dict(net.named_parameters())
        weights={k:params[k.removeprefix("bass.")].detach().cpu().clone() for k in names}
        all_weights[arm]=dict(scales=list(scales),parameters=weights,sha256=checkpoint.state_sha256(weights))
        states[arm]=checkpoint.state_sha256(net.state_dict())
    path=out/"native-blend.pt"
    if path.is_file() or replay:
        for arm in model.ARMS:
            loaded=model.load_deployed(p,digest,base,path,sha(path),arm)
            if states[arm]!=checkpoint.state_sha256(loaded["bass"].state_dict()):raise ArithmeticError("Restored native coefficients differ")
    else:
        checkpoint._atomic_save(path,dict(schema=model.SCHEMA,plan_sha256=digest,device=str(device),source=p["adapted_bass"],peers=p["peers"],
                                         teacher=p["teacher"],arms=all_weights,files=files))
    e=out/"endpoint.json";ep=dict(plan_sha256=digest,checkpoint_sha256=sha(path),device=str(device),weights=chosen,fits=fits,states=states,files=files)
    if replay:
        if ep!=read(e):raise ArithmeticError("CUDA native scaling replay differs")
        save(out/"recovery-verification.json",dict(plan_sha256=digest,endpoint_sha256=sha(e),device=str(device),native_tensors_exact=True,
                                                 first_render_exact=True,coefficients_exact=True))
    else:save(e,ep)
    print("Selected native scale pairs",chosen,flush=True)


def assess(p,digest,out,children,label):
    base=fader_null.peer_models(children);device=next(base.parameters()).device;end=read(out/"endpoint.json")
    heads={a:model.load_deployed(p,digest,base,out/"native-blend.pt",end["checkpoint_sha256"],a)["bass"] for a in model.ARMS}
    heads[model.CONTROL]=model.source(p,base)["bass"]
    gain=teacher_gain(p,device)
    scoring.score_panel(p,digest,out,children,label,device,lambda m,r,s:eval_native.measure(base,heads,m,r,s,gain,device),
                        interventions=study.views,kinds=study.KINDS)


def report(p,digest,out):
    e=out/"endpoint.json";end=read(e)
    if end["plan_sha256"]!=digest or sha(out/"native-blend.pt")!=end["checkpoint_sha256"]:raise ValueError("Changed native blend checkpoint")
    pairs=[(a,b) for a in (*model.ARMS,model.CONTROL) for b in ("parent","teacher")]
    pairs += [(a,model.CONTROL) for a in model.ARMS]+[("separate","tied"),("teacher","parent")]
    panels,files,coverage={},{},{}
    for label in ("development","transfer"):
        docs=[]
        for i,item in enumerate(p[label]):
            f=out/label/f"{i:03}.json";row=read(f)
            if row["plan_sha256"]!=digest or row["endpoint_sha256"]!=sha(e) or row["item"]!=item or row["device"]!="cuda:0":
                raise ValueError("Incomplete native blend assessment")
            files[label+"/"+f.name]=sha(f);docs.append(row)
        panels[label]={a+"_vs_"+b:scoring.summarize(docs,a,b,p["seed"],artist_metric=study.artist) for a,b in pairs}
        coverage[label]=dict(songs=len(docs),frames=sum(v["song"]["frames"] for v in docs))
    criteria={}
    for a in model.ARMS:
        t=panels["transfer"][a+"_vs_teacher"];dev=panels["development"][a+"_vs_teacher"]["bass"]["mean"]
        ge=lambda k,v:t[k]["mean"] is not None and t[k]["mean"]>=v
        criteria[a]=dict(bass=ge("bass",.035) and t["bass"]["ci975"][0]>0,other=ge("other",.015),four=ge("four_stems",.0125),
                         solo=ge("bass_solo",-.10),mute=ge("bass_absent",-.10),development=dev is not None and dev>=0,physical_and_frozen_outputs=True)
    passed={a:all(v.values()) for a,v in criteria.items()}
    save(out/"result.json",dict(plan_sha256=digest,endpoint_sha256=sha(e),fit_device=end["device"],panels=panels,files=files,coverage=coverage,
                               criteria=criteria,qualified_arms=passed,qualifies=any(passed.values())))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("stage",choices=("fit","replay","score","report","export"))
    ap.add_argument("--panel",choices=("development","transfer"));ap.add_argument("--arm",choices=model.ARMS);ap.add_argument("--onnx",type=Path)
    ap.add_argument("--plan",required=True,type=Path);ap.add_argument("--sha256",required=True);ap.add_argument("--output",required=True,type=Path)
    a=ap.parse_args();p=read(a.plan)
    if (sha(a.plan)!=a.sha256 or p["schema"]!=model.SCHEMA or p["fit_device"]!="cuda" or p["fit"]!=read(p["addresses"]["path"])["fit"]
            or tuple(p["objective"]["scale_grid"])!=model.GRID or (a.panel is not None)!=(a.stage=="score") or (a.arm is not None)!=(a.stage=="export")
            or (a.onnx is not None)!=(a.stage=="export") or any(sha(f)!=v for f,v in (p["source_bindings"]|p["input_bindings"]).items())):
        raise ValueError("Changed native interpolation protocol or stage")
    allowed(p);a.output.mkdir(exist_ok=True,parents=True)
    if a.stage=="report":report(p,a.sha256,a.output);return
    if a.stage=="export":
        from .conditioned_streaming_export import export_fp32
        end=read(a.output/"endpoint.json");peers=fader_null.peer_models(systems(p,"cpu"))
        net=model.load_deployed(p,a.sha256,peers,a.output/"native-blend.pt",end["checkpoint_sha256"],a.arm)
        meta=export_fp32(net,"second_pass",p["teacher_gain"],a.onnx,dict(arm=a.arm,plan_sha256=a.sha256,checkpoint_sha256=end["checkpoint_sha256"]))
        save(a.onnx.with_suffix(".json"),meta);return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("The registered native calibration GPU is required")
    configure(p["seed"],"cuda")
    if runtime("cuda")!=p["training_runtime"] or p["teacher_gain"]!=teacher_gain(p,"cuda"):raise ValueError("Changed native Bass runtime or teacher gain")
    children=systems(p,"cuda")
    if a.stage=="score":assess(p,a.sha256,a.output,children,a.panel)
    else:
        with record_lock(a.output/"fit.lock"):fit(p,a.sha256,a.output,children,a.stage=="replay")


if __name__=="__main__":main()
