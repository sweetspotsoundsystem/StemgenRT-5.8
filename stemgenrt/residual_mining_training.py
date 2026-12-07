"""Calibrate recovery of missed sources from residual Other and measure complete held songs."""
import argparse
import os
from pathlib import Path

import torch

from . import checkpoint, fader_null, reciprocal_training as reciprocal
from . import residual_mining as model
from .rejected_bass_attribution import solve
from .bandwise_drum_blend import teacher_gain
from .joint_residual_training import check_track, read_audio
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, record_lock, save, sha
from .vocal_symmetry_training import systems

KINDS = ("ordinary","solo","absent","drum_solo","drum_absent")


@torch.inference_mode()
def measure(peers,mix,refs,start,gain,device,weights=None):
    first,sources,moves=model.signals(peers,mix,device,gain,model.ARMS,refs["other"])
    zeros=lambda *shape:torch.zeros(*shape,device=device,dtype=torch.float64)
    n=len(mix);mass,signal=zeros(n),zeros(n,4)
    errors={arm:zeros(n,4) for arm in ("parent","teacher",*(weights or {}))}
    closures=dict.fromkeys(errors,0.)
    moments={arm:[zeros(n,3,3),zeros(n,3),zeros(n,3)] for arm in model.ARMS}
    for left in range(start,mix.shape[-1],131072):
        sl=slice(left,left+131072)
        pack=lambda values:torch.stack([v[...,sl].to(device) for v in values],1)
        m=mix[...,sl].to(device);teacher=pack(sources)
        d,b,v,_=teacher.unbind(1);ob=first[...,sl].to(device)
        expected=pack([refs[k] for k in fader_null.SOURCES]).double()
        signal+=expected.square().sum((2,3));mass+=m.double().square().sum((1,2))
        outputs={"parent":torch.stack((d,ob,v,m-((d+ob)+v)),1),"teacher":teacher}
        err=teacher.double()-expected
        for arm,waves in moves.items():
            change=pack(waves)
            if weights is None:
                fields=change.double().reshape(n,3,-1)
                g,leaf,background=moments[arm]
                g+=fields@fields.transpose(1,2)
                leaf+=(fields*err[:,:3].reshape(n,3,-1)).sum(2)
                background+=(fields@err[:,3].reshape(n,-1,1)).squeeze(-1)
            else:outputs[arm]=model.apply(m,teacher[:,:3],change,weights[arm])
        for arm,pred in outputs.items():
            errors[arm]+=(pred.double()-expected).square().sum((2,3))
            closures[arm]=max(closures[arm],float((pred.double().sum(1)-m).abs().max()))
    if max(closures.values())>2e-6 or any(not v.isfinite().all() for v in errors.values()):
        raise ArithmeticError("Residual mining lost waveform closure or a finite output")
    return [dict(frames=mix.shape[-1]-start,signal=signal[i].tolist(),mix_energy=float(mass[i]),
            errors={k:v[i].tolist() for k,v in errors.items()},closure=closures,
            **({"moments":{a:[piece[i].tolist() for piece in triple] for a,triple in moments.items()}} if weights is None else {})) for i in range(n)]


def fit(p,digest,out,children,replay):
    peers=fader_null.peer_models(children)
    device=next(peers.parameters()).device
    if device.type!="cuda":
        raise RuntimeError("Attribution fitting requires the registered GPU")
    gain=teacher_gain(p,device)
    make=lambda v:torch.tensor(v,device=device,dtype=torch.float64)
    gram={a:torch.zeros((3,3),device=device,dtype=torch.float64) for a in model.ARMS}
    rhs={a:torch.zeros_like(g[0]) for a,g in gram.items()}
    folder=out/"artists"
    folder.mkdir(exist_ok=True)
    seen,files=set(),{}
    for i,item in enumerate(p["fit"]):
        allowed(p)
        path=folder/f"{i:03}.json"
        if not path.is_file():
            if replay:
                raise ValueError("Incomplete residual-mining replay material")
            track=children[0][item["id"]]
            check_track(track,item)
            rows=[]
            for j,passage in enumerate(item["passages"]):
                allowed(p)
                at=passage["offset"]
                guards=j in (0,len(item["passages"])-1)
                mixes,ref=reciprocal.views(read_audio(track,at,p,seen),guards)
                records=measure(peers,mixes,ref,p["warmup_samples"],gain,device)
                rows.extend(dict(offset=at,kind=k,**v) for k,v in zip(KINDS if guards else KINDS[:1],records,strict=True))
            save(path,dict(item=item,device=str(device),plan_sha256=digest,rows=rows))
        doc=read(path)
        if doc["item"]!=item or doc["plan_sha256"]!=digest or doc["device"]!=str(device):
            raise ValueError("Changed fitting artist")
        files[path.name]=sha(path)
        for kind,mix_weight in zip(KINDS,(.8,.05,.05,.05,.05),strict=True):
            rows=[v for v in doc["rows"] if v["kind"]==kind]
            if len(rows)!=(8 if kind=="ordinary" else 2):
                raise ValueError("Incomplete residual-mining fitting views")
            floor=(.0001*make([v["mix_energy"] for v in rows]).sum()).clamp_min(1e-12)
            scales=make([v["errors"]["teacher"] for v in rows]).sum(0).clamp_min(floor)
            factor=.25*mix_weight/len(p["fit"])/scales
            for arm in model.ARMS:
                g,leaf,background=(make([v["moments"][arm][j] for v in rows]).sum(0) for j in range(3))
                gram[arm]+=factor[3]*g+torch.diag(factor[:3]*g.diag())
                rhs[arm]+=factor[3]*background-factor[:3]*leaf
        print("CUDA residual-mining artist",i+1,item["artist"],flush=True)
    allowed(p)
    weights={a:solve(gram[a],rhs[a],3,lower=0.).cpu() for a in model.ARMS}
    state=checkpoint.state_sha256(weights)
    path=out/"mining.pt"
    if path.exists() or replay:
        prior=model.load_weights(p,path,sha(path),digest,device)
        if any(not torch.equal(w,prior[k].cpu()) for k,w in weights.items()):
            raise ArithmeticError("Residual-mining coefficients did not recover")
    else:
        checkpoint._atomic_save(path,dict(schema=model.SCHEMA,device=str(device),plan_sha256=digest,
            teacher=p["teacher"],peers=p["peers"],weights=weights,state_sha256=state,files=files))
    end=dict(plan_sha256=digest,device=str(device),checkpoint_sha256=sha(path),state_sha256=state,weights={k:v.tolist() for k,v in weights.items()},
             gram={a:g.tolist() for a,g in gram.items()},rhs={a:v.tolist() for a,v in rhs.items()},files=files)
    if replay:
        if read(out/"endpoint.json")!=end:
            raise ValueError("Changed residual-mining endpoint")
        save(out/"recovery-verification.json",dict(plan_sha256=digest,device=str(device),identical_coefficients=True,endpoint_sha256=sha(out/"endpoint.json")))
    else:
        save(out/"endpoint.json",end)
    print("Residual-mining coefficients",end["weights"],flush=True)


def assess(p,digest,out,children,label):
    peers=fader_null.peer_models(children)
    device=next(peers.parameters()).device
    e=read(out/"endpoint.json")
    weights=model.load_weights(p,out/"mining.pt",e["checkpoint_sha256"],digest,device)
    gain=teacher_gain(p,device)
    reciprocal.score_panel(p,digest,out,children,label,device,lambda m,r,s:measure(peers,m,r,s,gain,device,weights))


def report(p,digest,out):
    ep=out/"endpoint.json"
    end=read(ep)
    if end["plan_sha256"]!=digest or end["checkpoint_sha256"]!=sha(out/"mining.pt"):
        raise ValueError("Changed residual-mining endpoint")
    pairs=[(a,b) for a in model.ARMS for b in ("parent","teacher")]+[("odd","raw"),("teacher","parent")]
    files,panels,coverage={},{},{}
    for label in ("development","transfer"):
        docs=[]
        for i,item in enumerate(p[label]):
            f=out/label/f"{i:03}.json"
            doc=read(f)
            if doc["item"]!=item or doc["plan_sha256"]!=digest or doc["endpoint_sha256"]!=sha(ep) or doc["device"]!="cuda:0":
                raise ValueError("Unexpected held-artist residual-mining row")
            docs.append(doc)
            files[label+"/"+f.name]=sha(f)
        panels[label]={a+"_vs_"+b:reciprocal.summarize(docs,a,b,p["seed"]) for a,b in pairs}
        coverage[label]=dict(songs=len(docs),frames=sum(x["song"]["frames"] for x in docs))
    def ge(t,k,q):
        return t[k]["mean"] is not None and t[k]["mean"]>=q
    criteria={}
    for a in model.PRACTICAL:
        t=panels["transfer"][a+"_vs_teacher"]
        lo=t["four_stems"]["ci975"][0]
        criteria[a]=dict(four=ge(t,"four_stems",.06) and lo is not None and lo>0,
              no_stem_loss=all(ge(t,k,-.03) for k in fader_null.SOURCES),two_sources=sum(ge(t,k,.03) for k in fader_null.SOURCES)>=2,
              development=ge(panels["development"][a+"_vs_teacher"],"four_stems",0),
              **{k:ge(t,k,-.10) for k in KINDS[1:]})
    passed={k:all(v.values()) for k,v in criteria.items()}
    save(out/"result.json",dict(plan_sha256=digest,endpoint_sha256=sha(ep),fit_device=end["device"],files=files,
            panels=panels,coverage=coverage,criteria=criteria,qualified_arms=passed,qualifies=any(passed.values())))
    print("Held residual-mining results",passed,flush=True)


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
        raise ValueError("Changed residual-mining plan or stage")
    allowed(p)
    a.output.mkdir(parents=True,exist_ok=True)
    if a.stage=="report":
        report(p,a.sha256,a.output)
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("Registered residual-mining GPU unavailable")
    configure(p["seed"],"cuda")
    if runtime("cuda")!=p["training_runtime"]:
        raise ValueError("Changed residual-mining runtime")
    children=systems(p,"cuda")
    if a.stage=="score":
        assess(p,a.sha256,a.output,children,a.panel)
    else:
        with record_lock(a.output/"fit.lock"):
            fit(p,a.sha256,a.output,children,a.stage=="replay")


if __name__=="__main__":
    main()
