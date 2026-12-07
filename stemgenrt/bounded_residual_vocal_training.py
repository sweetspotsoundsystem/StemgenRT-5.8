"""Fit and score per-hop constrained vocal recovery with the original frozen separator."""
import argparse
import os
from pathlib import Path

import torch

from . import bounded_residual_vocals as model, checkpoint, fader_null, instrument_vocal_training as scoring
from . import residual_vocal, residual_vocal_training as prior
from .bandwise_drum_blend import teacher_gain
from .instrument_conditioned_vocals import KINDS
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, record_lock, save, sha
from .vocal_symmetry_training import systems


def candidates():
    return {f"{arm}_{i}":(arm,x) for arm in model.ARMS for i,x in enumerate(model.STRENGTHS)}


def measure(peers,mix,truth,start,device,bass_gain,choices):
    base,outputs,cert=model.waveforms(peers,mix,device,bass_gain,choices)
    rows=scoring.score_signals(base,mix,truth,start,device,{},vocal_outputs=outputs)
    for i,row in enumerate(rows):
        row["bounds"]={k:v[i].tolist() for k,v in cert.items()}
        row["verified_hops"]=(mix.shape[-1]+127)//128
    return rows


def select(docs,arm,device):
    if torch.device(device).type!="cuda":
        raise RuntimeError("Select a bounded correction strength only on CUDA")
    roots=sorted({d["item"]["root"] for d in docs})
    values={k:{r:[] for r in roots} for k in ("vocals","other")}
    tensor=lambda rows:torch.tensor(rows,dtype=torch.float64,device=device)
    labels=[f"{arm}_{i}" for i in range(len(model.STRENGTHS))]
    for d in docs:
        ordinary=[r for r in d["rows"] if r["kind"]=="ordinary"]
        if len(ordinary)!=8 or any(sum(r["kind"]==key for r in d["rows"])!=2 for key in KINDS[1:3]):
            raise ValueError("Incomplete bounded vocal fitting artist")
        signal=tensor([r["signal"] for r in ordinary]).sum(0)
        base=tensor([r["errors"]["teacher"] for r in ordinary]).sum(0).clamp_min(1e-24)
        end=tensor([[r["errors"][k] for k in labels] for r in ordinary]).sum(0).clamp_min(1e-24)
        for key,col in (("vocals",2),("other",3)):
            if signal[col]>2e-5*sum(r["frames"] for r in ordinary):
                values[key][d["item"]["root"]].append(10*torch.log10(base[col]/end[:,col]))
    curves,coverage={},{}
    for name,groups in values.items():
        if any(len(v)==0 for v in groups.values()):
            raise ValueError("Insufficient eligible vocal calibration material")
        curves[name]=torch.stack([torch.stack(v).mean(0) for v in groups.values()]).mean(0)
        coverage[name]={r:len(v) for r,v in groups.items()}
    objective=.5*(curves["vocals"]+curves["other"])
    if not torch.isfinite(objective).all() or objective[0].item()!=0:
        raise ArithmeticError("Invalid bounded vocal calibration grid")
    # Strengths are ascending, so the first maximum is the smaller tied value.
    weight=tensor(model.STRENGTHS)[objective.argmax()].cpu()
    return weight,dict(curves={k:v.tolist() for k,v in curves.items()},objective=objective.tolist(),artists=coverage)


def fit(p,digest,out,children,replay):
    peers=fader_null.peer_models(children)
    device=next(peers.parameters()).device
    if device.type!="cuda":
        raise RuntimeError("Fit bounded vocals only on the registered GPU")
    gain=teacher_gain(p,device)
    all_choices=candidates()
    docs,files=prior.collect_fit(p,digest,out,children,replay,device,
                                lambda m,r,s:measure(peers,m,r,s,device,gain,all_choices))
    allowed(p)
    weights,fits={},{}
    for a in model.ARMS:
        weights[a],fits[a]=select(docs,a,device)
    state=checkpoint.state_sha256(weights)
    path=out/"bounded.pt"
    if path.exists() or replay:
        saved=torch.load(path,map_location="cpu",weights_only=True)
        if saved["state_sha256"]!=state or saved["files"]!=files:
            raise ArithmeticError("Recovered bounded vocal fit differs")
        model.load_weights(p,path,sha(path),digest,device)
    else:
        checkpoint._atomic_save(path,dict(schema=model.SCHEMA,plan_sha256=digest,device=str(device),peers=p["peers"],
                                teacher=p["teacher"],control=p["mining_control"],state_sha256=state,files=files,weights=weights))
    ep=out/"endpoint.json"
    computed=dict(plan_sha256=digest,device=str(device),checkpoint_sha256=sha(path),state_sha256=state,files=files,
                  fits=fits,weights={k:w.item() for k,w in weights.items()},frozen_gain=residual_vocal.frozen_gain(p,device).item())
    if replay:
        if read(ep)!=computed:
            raise ValueError("Bounded vocal CUDA replay changed")
        save(out/"recovery-verification.json",dict(plan_sha256=digest,endpoint_sha256=sha(ep),device=str(device),identical_coefficients=True))
    else:
        save(ep,computed)
    print("Bounded strengths",computed["weights"],flush=True)


def assess(p,digest,out,children,label):
    peers=fader_null.peer_models(children)
    device=next(peers.parameters()).device
    end=read(out/"endpoint.json")
    weights=model.load_weights(p,out/"bounded.pt",end["checkpoint_sha256"],digest,device)
    choices={a:(a,w.item()) for a,w in weights.items()}
    choices[residual_vocal.CONTROL]=(residual_vocal.CONTROL,residual_vocal.frozen_gain(p,device).item())
    gain=teacher_gain(p,device)
    scoring.score_panel(p,digest,out,children,label,device,lambda m,r,s:measure(peers,m,r,s,device,gain,choices))


def report(p,digest,out):
    ep=out/"endpoint.json"
    end=read(ep)
    if end["plan_sha256"]!=digest or end["checkpoint_sha256"]!=sha(out/"bounded.pt"):
        raise ValueError("Changed bounded vocal endpoint")
    arms=(*model.ARMS,residual_vocal.CONTROL)
    pairs=[(a,b) for a in arms for b in ("parent","teacher")]+[(a,residual_vocal.CONTROL) for a in model.ARMS]
    pairs += [("nearest_waveform","along_correction"),("teacher","parent")]
    files,panels,coverage=prior.summarize_results(p,digest,out,arms,pairs)
    certificates={}
    for label in ("development","transfer"):
        max_ratio={a:[0.,0.] for a in model.ARMS}
        count=0
        for i in range(len(p[label])):
            doc=read(out/label/f"{i:03}.json")
            rows=[doc["song"],*(g[k] for g in doc["guards"] for k in KINDS[1:])]
            for row in rows:
                count+=row["verified_hops"]
                for a in model.ARMS:
                    values=row["bounds"][a]
                    if len(values)!=2 or any(not 0<=v<=model.FACTOR*(1+1e-14) for v in values):
                        raise ArithmeticError("Unverified isolated or muted vocal hop")
                    max_ratio[a]=[max(x,y) for x,y in zip(max_ratio[a],values,strict=True)]
        certificates[label]=dict(hops_per_arm=count,worst_energy_ratios=max_ratio)
    criteria={}
    for a in model.ARMS:
        tab=panels["transfer"][a+"_vs_teacher"]
        def meets(k,s):
            return tab[k]["mean"] is not None and tab[k]["mean"]>=s
        dev=panels["development"][a+"_vs_teacher"]["vocals"]["mean"]
        criteria[a]=dict(vocals=meets("vocals",.03) and tab["vocals"]["ci975"][0]>0,other=meets("other",.02),
                         four=meets("four_stems",.0125),solo=meets("vocal_solo",-.05),muted=meets("vocal_absent",-.05),
                         development=dev is not None and dev>=-.01,per_hop_bounds=True,frozen_drums_and_bass=True)
    passed={a:all(v.values()) for a,v in criteria.items()}
    save(out/"result.json",dict(plan_sha256=digest,endpoint_sha256=sha(ep),fit_device=end["device"],files=files,
                               panels=panels,criteria=criteria,coverage=coverage,qualified_arms=passed,
                               qualifies=any(passed.values()),certificates=certificates))
    print("Held bounded vocal results",passed,flush=True)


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
        raise ValueError("Changed bounded residual vocal plan or stage")
    allowed(p)
    a.output.mkdir(parents=True,exist_ok=True)
    if a.stage=="report":
        report(p,a.sha256,a.output)
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("Registered bounded residual vocal GPU unavailable")
    configure(p["seed"],"cuda")
    if runtime("cuda")!=p["training_runtime"]:
        raise ValueError("Changed bounded residual vocal runtime")
    children=systems(p,"cuda")
    if a.stage=="score":
        assess(p,a.sha256,a.output,children,a.panel)
    else:
        with record_lock(a.output/"fit.lock"):
            fit(p,a.sha256,a.output,children,a.stage=="replay")


if __name__=="__main__":
    main()
