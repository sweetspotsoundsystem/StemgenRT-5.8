"""Select native vocal frequency-band heads on disjoint physical audio intervals."""
import argparse
import os
from pathlib import Path

import torch

from . import checkpoint, fader_null, instrument_vocal_training as scoring
from . import projected_vocal_expert as projected, stereo_wiener_training as study, vocal_band_heads as model
from .bandwise_drum_blend import teacher_gain
from .joint_residual_training import check_track,read_audio
from .joint_teacher_training import configure,runtime
from .peer_readout_training import allowed,read,record_lock,save,sha
from .vocal_symmetry_training import systems

METRICS=("vocals","other","vocals_solo","vocals_absent")


def views(media):
    mix,vocal=media["mixture"],media["vocals"]
    w=torch.stack((mix,vocal,mix-vocal))
    references={}
    for k in fader_null.SOURCES:
        v=media[k];z=torch.zeros_like(v)
        references[k]=torch.stack((v,v,z)) if k=="vocals" else torch.stack((v,z,v))
    return w,references


def select(docs,arm,device):
    if torch.device(device).type!="cuda":raise RuntimeError("Fit the native parameter surface on CUDA")
    candidates=[s for s in model.choices() if arm=="band_donors" or len(set(s))==1]
    if arm not in model.ARMS:raise ValueError("Unknown scaling rule")
    roots=sorted({d["item"]["root"] for d in docs})
    groups={k:{r:[] for r in roots} for k in METRICS}
    def make(x):return torch.tensor(x,dtype=torch.float64,device=device)
    for doc in docs:
        rows=doc["rows"]
        if len(rows)!=4:raise ValueError("Missing disjoint calibration passages")
        for k,kind,index in (("vocals",0,2),("other",0,3),("vocals_solo",1,2),("vocals_absent",2,2)):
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
    objective=.65*curves["vocals"]+.35*curves["other"]
    baseline=candidates.index((0,0,0))
    feasible=torch.ones_like(objective,dtype=torch.bool)
    for k,floor in (("vocals",-.003),("other",-.012),("vocals_solo",-.030),("vocals_absent",-.030)):
        feasible &= curves[k]-curves[k][baseline]>=floor
    if not feasible[baseline] or not objective.isfinite().all():
        raise ArithmeticError("The locked projected donor must be available in calibration")
    chosen=int(objective.masked_fill(~feasible,-torch.inf).argmax().item())
    return candidates[chosen],dict(choices=[list(v) for v in candidates],objective=objective.tolist(),admissible=feasible.tolist(),
                                  mean={k:v.tolist() for k,v in curves.items()},lower_decile={k:v.tolist() for k,v in lower.items()},artists=counts)


@torch.inference_mode()
def fit(p,digest,out,children,replay):
    base=fader_null.peer_models(children);device=next(base.parameters()).device
    if device.type!="cuda":raise RuntimeError("Native weight fitting requires CUDA")
    donors=model.sources(p,base)
    heads={model.name(s):model.compose(donors,s) for s in model.choices()}
    for i,source in enumerate(donors):
        if checkpoint.state_sha256(heads[model.name((i,i,i))].state_dict())!=checkpoint.state_sha256(source.state_dict()):
            raise ArithmeticError("The native grid lost a uniform source endpoint")
    folder=out/"artists";folder.mkdir(exist_ok=True);docs=[];files={};seen=set();gain=teacher_gain(p,device)
    def row(address):
        track=children[0][address["id"]];check_track(track,address)
        media=read_audio(track,address["offset"],p|{"scored_samples":65536},seen)
        mix,refs=views(media)
        return projected.measure(base,heads,mix,refs,p["warmup_samples"],device,gain,p["correction_gain"])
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
    for arm in model.ARMS:
        scales,diagnostic=select(docs,arm,device)
        chosen[arm]=list(scales);fits[arm]=diagnostic;net=heads[model.name(scales)]
        weights={k:v.detach().cpu().clone() for k,v in net.named_parameters() if k.startswith("backbone.mask_heads.")}
        states[arm]=checkpoint.state_sha256(net.state_dict())
        all_weights[arm]=dict(choices=list(scales),parameters=weights,sha256=checkpoint.state_sha256(weights),native_sha256=states[arm])
    path=out/"vocal-heads.pt"
    if path.is_file() or replay:
        for arm in model.ARMS:
            loaded=model.load_donor(p,digest,base,path,sha(path),arm)
            if states[arm]!=checkpoint.state_sha256(loaded.state_dict()):raise ArithmeticError("Restored native coefficients differ")
    else:
        checkpoint._atomic_save(path,dict(schema=model.SCHEMA,plan_sha256=digest,device=str(device),priority_source=p["priority_source"],projected_reference=p["projected_reference"],peers=p["peers"],
                                         teacher=p["teacher"],arms=all_weights,files=files))
    e=out/"endpoint.json";ep=dict(plan_sha256=digest,checkpoint_sha256=sha(path),device=str(device),weights=chosen,fits=fits,states=states,files=files)
    if replay:
        if ep!=read(e):raise ArithmeticError("CUDA native head replay differs")
        save(out/"recovery-verification.json",dict(plan_sha256=digest,endpoint_sha256=sha(e),device=str(device),native_tensors_exact=True,
                                                 first_render_exact=True,coefficients_exact=True))
    else:save(e,ep)
    print("Selected native vocal band choices",chosen,flush=True)


def assess(p,digest,out,children,label):
    base=fader_null.peer_models(children);device=next(base.parameters()).device;end=read(out/"endpoint.json")
    heads={a:model.load_donor(p,digest,base,out/"vocal-heads.pt",end["checkpoint_sha256"],a) for a in model.ARMS}
    heads.update(dict(zip(model.DONORS,model.sources(p,base),strict=True)))
    def score(w,ref,start):
        return projected.measure(base,heads,w,ref,start,device,p["teacher_gain"],p["correction_gain"])
    scoring.score_panel(p,digest,out,children,label,device,score,interventions=study.views,kinds=study.KINDS)


def report(p,digest,out):
    ep=out/"endpoint.json";end=read(ep)
    if end["plan_sha256"]!=digest or sha(out/"vocal-heads.pt")!=end["checkpoint_sha256"]:
        raise ValueError("Changed native vocal band endpoint")
    arms=(*model.ARMS,*model.DONORS)
    pairs=[(a,b) for a in arms for b in ("parent","teacher")]
    pairs.extend((a,b) for a in model.ARMS for b in model.DONORS)
    pairs.extend([("band_donors","one_donor"),("teacher","parent")])
    panels,files,coverage,cert=study.summarize_results(p,digest,out,arms,pairs)
    crit={}
    for a in model.ARMS:
        tab=panels["transfer"][a+"_vs_teacher"];prev=panels["transfer"][a+"_vs_projected"]
        dev=panels["development"][a+"_vs_teacher"]["vocals"]["mean"]
        ge=lambda key,val:tab[key]["mean"] is not None and tab[key]["mean"]>=val
        adv=prev["vocals"]
        crit[a]=dict(vocals=ge("vocals",.030) and tab["vocals"]["ci975"][0]>0,other=ge("other",.040),four=ge("four_stems",.018),
                     better_vocal=adv["mean"] is not None and adv["mean"]>=.010 and adv["ci95"][0]>0,
                     previous_four=prev["four_stems"]["mean"] is not None and prev["four_stems"]["mean"]>=0,
                     development=dev is not None and dev>=0,interventions=all(ge(k,-.05) for k in study.KINDS[1:]),
                     drums_bass_exact=all(tab[k]["mean"]==0 for k in ("drums","bass")),vocal_bounds=True)
    passed={a:all(v.values()) for a,v in crit.items()}
    save(out/"result.json",dict(plan_sha256=digest,endpoint_sha256=sha(ep),fit_device=end["device"],files=files,panels=panels,
                               coverage=coverage,certificates=cert,criteria=crit,qualified_arms=passed,qualifies=any(passed.values())))
    print("Native vocal band result",passed,flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("stage",choices=("fit","replay","score","report","export"))
    ap.add_argument("--panel",choices=("development","transfer"));ap.add_argument("--arm",choices=model.ARMS);ap.add_argument("--onnx",type=Path)
    ap.add_argument("--plan",required=True,type=Path);ap.add_argument("--sha256",required=True);ap.add_argument("--output",required=True,type=Path)
    a=ap.parse_args();p=read(a.plan)
    if (sha(a.plan)!=a.sha256 or p["schema"]!=model.SCHEMA or p["fit_device"]!="cuda" or p["fit"]!=read(p["addresses"]["path"])["fit"]
            or tuple(p["objective"]["donors"])!=model.DONORS or tuple(p["objective"]["bin_edges"])!=model.EDGES or (a.panel is not None)!=(a.stage=="score") or (a.arm is not None)!=(a.stage=="export")
            or (a.onnx is not None)!=(a.stage=="export") or any(sha(f)!=v for f,v in (p["source_bindings"]|p["input_bindings"]).items())):
        raise ValueError("Changed native interpolation protocol or stage")
    allowed(p);a.output.mkdir(exist_ok=True,parents=True)
    if a.stage=="report":report(p,a.sha256,a.output);return
    if a.stage=="export":
        from .band_export import export_fp32
        end=read(a.output/"endpoint.json");peers=fader_null.peer_models(systems(p,"cpu"))
        net=model.load_donor(p,a.sha256,peers,a.output/"vocal-heads.pt",end["checkpoint_sha256"],a.arm)
        meta=export_fp32(net,a.onnx)
        save(a.onnx.with_suffix(".json"),meta);return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("The registered native calibration GPU is required")
    configure(p["seed"],"cuda")
    if runtime("cuda")!=p["training_runtime"] or p["teacher_gain"]!=teacher_gain(p,"cuda") or p["correction_gain"]!=projected.strength(p,"cuda"):raise ValueError("Changed native band runtime or teacher gain")
    children=systems(p,"cuda")
    if a.stage=="score":assess(p,a.sha256,a.output,children,a.panel)
    else:
        with record_lock(a.output/"fit.lock"):fit(p,a.sha256,a.output,children,a.stage=="replay")


if __name__=="__main__":main()
