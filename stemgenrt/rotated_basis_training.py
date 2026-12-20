"""Calibrate orthogonal stereo-view ensembles and compare them on complete artist recordings."""
import argparse
import itertools
import os
from pathlib import Path

import torch

from . import checkpoint,fader_null,instrument_vocal_training as scoring,rotated_stereo_basis as model
from . import stereo_wiener as stems,stereo_wiener_training as study
from .bandwise_drum_blend import teacher_gain
from .joint_teacher_training import configure,runtime
from .peer_readout_training import allowed,read,record_lock,save,sha
from .vocal_symmetry_training import systems


def tuples():
    return sorted(itertools.product(model.STRENGTHS,repeat=3),key=lambda w:(sum(w),w))


@torch.inference_mode()
def measure(peers,mix,truth,start,gain,device,weights=None,polarity=None):
    n=len(mix);zeros=lambda *dims:torch.zeros(*dims,dtype=torch.float64,device=device)
    mass=zeros(n);signal=zeros(n,4)
    names=("parent","teacher",*((model.CONTROL,*model.ARMS) if weights is not None else ()))
    errors={k:zeros(n,4) for k in names};closure={k:zeros(n) for k in names}
    moments={a:[zeros(n,3,3),zeros(n,3),zeros(n,3)] for a in model.ARMS}
    maxima={a:zeros(n,3,2) for a in model.ARMS}
    for at,m,first,base,ends,sign in model.blocks(peers,mix,device,gain,control=weights is not None):
        local=max(0,start-at);right=at+m.shape[-1]
        outputs={"parent":stems.complete(m,torch.stack((base[:,0],first,base[:,2]),1)),"teacher":stems.complete(m,base)}
        for a,end in ends.items():
            three=end if weights is None else model.apply(m,base,end,weights[a])
            maxima[a]=torch.maximum(maxima[a],stems.certify(m,base,three))
            if weights is not None:outputs[a]=stems.complete(m,three)
        if right<=start:continue
        expected=torch.stack([truth[k][...,at+local:right].to(device) for k in fader_null.SOURCES],1).double()
        if weights is None:
            err=outputs["teacher"][...,local:].double()-expected
            for a,end in ends.items():
                x=(end[...,local:].double()-base[...,local:].double()).flatten(2)
                gram,leaf,background=moments[a]
                gram+=x@x.transpose(1,2)
                leaf+=(x*err[:,:3].flatten(2)).sum(2)
                background+=(x@err[:,3].flatten(1)[:,:,None]).squeeze(2)
        else:
            merged=(base.double()+(.5*polarity)*(sign.double()-base.double())).float()
            outputs[model.CONTROL]=stems.complete(m,merged)
        mass+=m[...,local:].double().square().sum((1,2))
        signal+=expected.square().sum((2,3))
        for a,out in outputs.items():
            wave=out[...,local:].double();errors[a]+=(wave-expected).square().sum((2,3))
            closure[a]=torch.maximum(closure[a],(wave.sum(1)-m[...,local:]).abs().amax((1,2)))
    if any(not v.isfinite().all() for v in errors.values()) or any(v.max()>2e-6 for v in closure.values()):
        raise ArithmeticError("Invalid stereo-basis score or mixture closure")
    return [dict(frames=mix.shape[-1]-start,mix_energy=mass[i].item(),signal=signal[i].tolist(),
                 errors={k:t[i].tolist() for k,t in errors.items()},closure={k:t[i].item() for k,t in closure.items()},
                 bounds={a:t[i].tolist() for a,t in maxima.items()},verified_hops=(mix.shape[-1]+127)//128,
                 **({"moments":{a:[u[i].tolist() for u in vals] for a,vals in moments.items()}} if weights is None else {})) for i in range(n)]


def select(docs,arm,device):
    if torch.device(device).type!="cuda":raise RuntimeError("Fit stereo basis contributions on CUDA")
    make=lambda vals:torch.tensor(vals,dtype=torch.float64,device=device)
    ws=make(tuples());roots=sorted({d["item"]["root"] for d in docs})
    contributions={s:{r:[] for r in roots} for s in fader_null.SOURCES}
    for doc in docs:
        rows=doc["rows"]
        if len(rows)!=8:raise ValueError("Missing training passages")
        e=make([v["errors"]["teacher"] for v in rows]).sum(0)
        g,l,o=(make([v["moments"][arm][j] for v in rows]).sum(0) for j in range(3))
        leaf=e[:3]+2*ws*l+ws.square()*g.diag()
        other=e[3]-2*(ws@o)+(ws*(ws@g)).sum(1)
        db=10*torch.log10(e.clamp_min(1e-24)/torch.cat((leaf,other[:,None]),1).clamp_min(1e-24))
        signal=make([v["signal"] for v in rows]).sum(0)
        for j,s in enumerate(fader_null.SOURCES):
            if signal[j]>2e-5*sum(v["frames"] for v in rows):contributions[s][doc["item"]["root"]].append(db[:,j])
    curves,counts={},{}
    for s,groups in contributions.items():
        if not all(groups.values()):raise ValueError("Missing eligible source observations")
        curves[s]=torch.stack([torch.stack(v).mean(0) for v in groups.values()]).mean(0)
        counts[s]={r:len(v) for r,v in groups.items()}
    objective=torch.stack(list(curves.values())).mean(0)
    if not objective.isfinite().all() or objective[0].item()!=0:raise ArithmeticError("Invalid stereo basis objective")
    return ws[objective.argmax()].cpu(),dict(objective=objective.tolist(),curves={s:v.tolist() for s,v in curves.items()},artists=counts)


def fit(p,digest,out,children,replay):
    peers=fader_null.peer_models(children);device=next(peers.parameters()).device
    if device.type!="cuda":raise RuntimeError("Rotated-basis training requires CUDA")
    gain=teacher_gain(p,device)
    docs,files=study.collect_fit(p,digest,out,children,replay,device,lambda m,r,s:measure(peers,m,r,s,gain,device))
    allowed(p);weights={};diagnostics={}
    for a in model.ARMS:weights[a],diagnostics[a]=select(docs,a,device)
    state=checkpoint.state_sha256(weights);path=out/"basis.pt"
    if path.exists() or replay:
        saved=model.load_weights(p,path,sha(path),digest,device)
        if any(not torch.equal(saved[k].cpu(),w) for k,w in weights.items()):raise ValueError("Recovered stereo basis state differs")
    else:
        checkpoint._atomic_save(path,dict(schema=model.SCHEMA,device=str(device),plan_sha256=digest,peers=p["peers"],teacher=p["teacher"],
                                         control=p["polarity_control"],weights=weights,state_sha256=state,files=files))
    ep=out/"endpoint.json";end=dict(plan_sha256=digest,checkpoint_sha256=sha(path),state_sha256=state,device=str(device),
                                    fits=diagnostics,files=files,weights={k:w.tolist() for k,w in weights.items()},polarity=model.original_polarity(p,device))
    if replay:
        if read(ep)!=end:raise ArithmeticError("Stereo-basis CUDA fit replay changed")
        save(out/"recovery-verification.json",dict(plan_sha256=digest,endpoint_sha256=sha(ep),device=str(device),identical_coefficients=True))
    else:save(ep,end)
    print("Fitted stereo basis strengths",end["weights"],flush=True)


def assess(p,digest,out,children,label):
    peers=fader_null.peer_models(children);device=next(peers.parameters()).device
    w=model.load_weights(p,out/"basis.pt",read(out/"endpoint.json")["checkpoint_sha256"],digest,device)
    gain=teacher_gain(p,device);polarity=model.original_polarity(p,device)
    scoring.score_panel(p,digest,out,children,label,device,lambda m,r,s:measure(peers,m,r,s,gain,device,w,polarity),
                        interventions=study.views,kinds=study.KINDS)


def report(p,digest,out):
    ep=out/"endpoint.json";end=read(ep)
    if end["plan_sha256"]!=digest or sha(out/"basis.pt")!=end["checkpoint_sha256"]:raise ValueError("Changed stereo basis endpoint")
    pairs=[(a,b) for a in (*model.ARMS,model.CONTROL) for b in ("parent","teacher")]+[(a,model.CONTROL) for a in model.ARMS]
    pairs += [("rotation_pair","mid_side"),("teacher","parent")]
    panels,files,coverage,certificates=study.summarize_results(p,digest,out,model.ARMS,pairs)
    criteria={}
    for a in model.ARMS:
        q=panels["transfer"][a+"_vs_teacher"];dev=panels["development"][a+"_vs_teacher"]["four_stems"]["mean"]
        comp=panels["transfer"][a+"_vs_"+model.CONTROL]["four_stems"]["mean"]
        def ge(k,t):return q[k]["mean"] is not None and q[k]["mean"]>=t
        criteria[a]=dict(four=ge("four_stems",.050) and q["four_stems"]["ci975"][0]>0,
                         no_source_loss=all(ge(k,-.020) for k in fader_null.SOURCES),two_gains=sum(ge(k,.030) for k in fader_null.SOURCES)>=2,
                         interventions=all(ge(k,-.05) for k in study.KINDS[1:]),development=dev is not None and dev>=0,
                         versus_polarity=comp is not None and comp>=.005,per_hop_bounds=True)
    passed={a:all(v.values()) for a,v in criteria.items()}
    save(out/"result.json",dict(plan_sha256=digest,endpoint_sha256=sha(ep),fit_device=end["device"],files=files,
                               panels=panels,coverage=coverage,certificates=certificates,criteria=criteria,qualified_arms=passed,qualifies=any(passed.values())))
    print("Held rotated basis comparison",passed,flush=True)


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
        raise ValueError("Changed rotated stereo basis plan or stage")
    allowed(p)
    a.output.mkdir(parents=True,exist_ok=True)
    if a.stage=="report":
        report(p,a.sha256,a.output)
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("Registered rotated stereo basis GPU unavailable")
    configure(p["seed"],"cuda")
    if runtime("cuda")!=p["training_runtime"]:
        raise ValueError("Changed rotated stereo basis runtime")
    children=systems(p,"cuda")
    if a.stage=="score":
        assess(p,a.sha256,a.output,children,a.panel)
    else:
        with record_lock(a.output/"fit.lock"):
            fit(p,a.sha256,a.output,children,a.stage=="replay")


if __name__=="__main__":
    main()
