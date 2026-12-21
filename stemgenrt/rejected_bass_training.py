"""Train Drums/Other attribution of the rejected Bass signal on held-out-source interventions."""
import argparse
import os
from pathlib import Path

import torch

from . import checkpoint, fader_null, reciprocal_training as reciprocal
from . import rejected_bass_attribution as model
from .bandwise_drum_blend import teacher_gain
from .joint_residual_training import check_track, read_audio
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, record_lock, save, sha
from .vocal_symmetry_training import systems

KINDS = ("ordinary","solo","absent","drum_solo","drum_absent")


@torch.inference_mode()
def measure(peers,mix,refs,start,gain,device,weights=None):
    first,drums,bass,vocals,other=model.signals(peers,mix,device,gain)
    zeros=lambda *shape:torch.zeros(*shape,device=device,dtype=torch.float64)
    n=len(mix)
    errors={k:zeros(n,4) for k in ("parent","teacher",*(weights or {}))}
    closure=dict.fromkeys(errors,0.)
    signal,mass=zeros(n,4),zeros(n)
    gram,ed,eo=zeros(n,3,3),zeros(n,3),zeros(n,3)
    for left,basis in model.blocks(drums,other,first-bass,device):
        offset=max(start-left,0)
        if offset>=basis.shape[-1]:
            continue
        sl=slice(left+offset,left+basis.shape[-1])
        basis=basis[...,offset:]
        m,d,b,v,ob,o=[x[...,sl].to(device) for x in (mix,drums,bass,vocals,first,other)]
        expected=torch.stack([refs[s][...,sl].to(device) for s in fader_null.SOURCES],1).double()
        teacher=torch.stack((d,b,v,o),1)
        mass+=m.double().square().sum((1,2))
        signal+=expected.square().sum((2,3))
        outputs={"parent":torch.stack((d,ob,v,m-((d+ob)+v)),1),"teacher":teacher}
        if weights is None:
            fields=basis.double().transpose(1,2).reshape(n,3,-1)
            gram+=fields@fields.transpose(1,2)
            err=teacher.double()-expected
            ed+=(fields@err[:,0].reshape(n,-1,1)).squeeze(-1)
            eo+=(fields@err[:,3].reshape(n,-1,1)).squeeze(-1)
        else:
            outputs.update({k:model.allocate(m,d,b,v,basis,w) for k,w in weights.items()})
        for k,pred in outputs.items():
            errors[k]+=(pred.double()-expected).square().sum((2,3))
            closure[k]=max(closure[k],float((pred.double().sum(1)-m).abs().max()))
    if max(closure.values())>2e-6 or any(not torch.isfinite(e).all() for e in errors.values()):
        raise ArithmeticError("Attribution or physical mixture closure failed")
    return [dict(frames=mix.shape[-1]-start,signal=signal[i].tolist(),mix_energy=float(mass[i]),
             errors={k:v[i].tolist() for k,v in errors.items()},closure=closure,
             **({"gram":gram[i].tolist(),"drums_cross":ed[i].tolist(),"other_cross":eo[i].tolist()} if weights is None else {}))
            for i in range(n)]


def fit(p,digest,out,children,replay):
    peers=fader_null.peer_models(children)
    device=next(peers.parameters()).device
    if device.type!="cuda":
        raise RuntimeError("Attribution fitting requires the registered GPU")
    gain=teacher_gain(p,device)
    make=lambda v:torch.tensor(v,device=device,dtype=torch.float64)
    gram=torch.zeros((3,3),device=device,dtype=torch.float64)
    rhs=torch.zeros_like(gram[0])
    folder=out/"artists"
    folder.mkdir(exist_ok=True)
    seen,files=set(),{}
    for i,item in enumerate(p["fit"]):
        allowed(p)
        path=folder/f"{i:03}.json"
        if not path.is_file():
            if replay:
                raise ValueError("Incomplete attribution replay material")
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
                raise ValueError("Incomplete attribution fitting views")
            floor=(.0001*make([v["mix_energy"] for v in rows]).sum()).clamp_min(1e-12)
            scales=make([v["errors"]["teacher"] for v in rows]).sum(0).clamp_min(floor)
            gd,go=(.5*mix_weight/len(p["fit"])/scales[j] for j in (0,3))
            gram+=(gd+go)*make([v["gram"] for v in rows]).sum(0)
            rhs+=go*make([v["other_cross"] for v in rows]).sum(0)-gd*make([v["drums_cross"] for v in rows]).sum(0)
        print("CUDA attribution artist",i+1,item["artist"],flush=True)
    allowed(p)
    weights={k:model.solve(gram,rhs,n).cpu() for k,n in zip(model.ARMS,(1,3),strict=True)}
    state=checkpoint.state_sha256(weights)
    path=out/"attribution.pt"
    if path.exists() or replay:
        prior=model.load_weights(p,path,sha(path),digest,device)
        if any(not torch.equal(w,prior[k].cpu()) for k,w in weights.items()):
            raise ArithmeticError("Attribution coefficients did not recover")
    else:
        checkpoint._atomic_save(path,dict(schema=model.SCHEMA,device=str(device),plan_sha256=digest,
            teacher=p["teacher"],peers=p["peers"],weights=weights,state_sha256=state,files=files))
    end=dict(plan_sha256=digest,device=str(device),checkpoint_sha256=sha(path),state_sha256=state,weights={k:v.tolist() for k,v in weights.items()},
             gram=gram.tolist(),rhs=rhs.tolist(),files=files)
    if replay:
        if read(out/"endpoint.json")!=end:
            raise ValueError("Changed attribution endpoint")
        save(out/"recovery-verification.json",dict(plan_sha256=digest,device=str(device),identical_coefficients=True,endpoint_sha256=sha(out/"endpoint.json")))
    else:
        save(out/"endpoint.json",end)
    print("Attribution coefficients",end["weights"],flush=True)


def assess(p,digest,out,children,label):
    peers=fader_null.peer_models(children)
    device=next(peers.parameters()).device
    e=read(out/"endpoint.json")
    weights=model.load_weights(p,out/"attribution.pt",e["checkpoint_sha256"],digest,device)
    gain=teacher_gain(p,device)
    reciprocal.score_panel(p,digest,out,children,label,device,lambda m,r,s:measure(peers,m,r,s,gain,device,weights))


def report(p,digest,out):
    ep=out/"endpoint.json"
    end=read(ep)
    if end["plan_sha256"]!=digest or end["checkpoint_sha256"]!=sha(out/"attribution.pt"):
        raise ValueError("Changed attribution endpoint")
    pairs=[(a,b) for a in model.ARMS for b in ("parent","teacher")]+[("projected","constant"),("teacher","parent")]
    files,panels,coverage={},{},{}
    for label in ("development","transfer"):
        docs=[]
        for i,item in enumerate(p[label]):
            f=out/label/f"{i:03}.json"
            doc=read(f)
            if doc["item"]!=item or doc["plan_sha256"]!=digest or doc["endpoint_sha256"]!=sha(ep) or doc["device"]!="cuda:0":
                raise ValueError("Unexpected held-artist attribution row")
            docs.append(doc)
            files[label+"/"+f.name]=sha(f)
            for m in [doc["song"],*[g[k] for g in doc["guards"] for k in KINDS[1:]]]:
                for a in model.ARMS:
                    if m["errors"][a][1:3]!=m["errors"]["teacher"][1:3]:
                        raise ArithmeticError("Attribution changed Bass or Vocals")
        panels[label]={a+"_vs_"+b:reciprocal.summarize(docs,a,b,p["seed"]) for a,b in pairs}
        coverage[label]=dict(songs=len(docs),frames=sum(x["song"]["frames"] for x in docs))
    def ge(t,k,q):
        return t[k]["mean"] is not None and t[k]["mean"]>=q
    criteria={}
    for a in model.ARMS:
        t=panels["transfer"][a+"_vs_teacher"]
        lo=t["drums"]["ci975"][0]
        criteria[a]=dict(drums=ge(t,"drums",.04) and lo is not None and lo>0,other=ge(t,"other",-.02),four=ge(t,"four_stems",.010),
                         drum_solo=ge(t,"drum_solo",-.10),drum_absent=ge(t,"drum_absent",-.10),development=ge(panels["development"][a+"_vs_teacher"],"drums",0))
    passed={k:all(v.values()) for k,v in criteria.items()}
    save(out/"result.json",dict(plan_sha256=digest,endpoint_sha256=sha(ep),fit_device=end["device"],files=files,
            panels=panels,coverage=coverage,criteria=criteria,qualified_arms=passed,qualifies=any(passed.values())))
    print("Held attribution results",passed,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("fit","replay","score","report","export"))
    cli.add_argument("--plan",type=Path,required=True)
    cli.add_argument("--sha256",required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--panel",choices=("development","transfer"))
    cli.add_argument("--arm",choices=model.ARMS)
    cli.add_argument("--onnx",type=Path)
    a=cli.parse_args()
    p=read(a.plan)
    if (sha(a.plan)!=a.sha256 or p["schema"]!=model.SCHEMA or p["fit_device"]!="cuda" or tuple(p["objective"]["arms"])!=model.ARMS
            or (a.stage=="score")!=(a.panel is not None) or (a.stage=="export")!=(a.arm is not None)
            or (a.stage=="export")!=(a.onnx is not None) or any(sha(f)!=h for f,h in (p["source_bindings"]|p["input_bindings"]).items())):
        raise ValueError("Changed attribution plan or stage")
    allowed(p)
    a.output.mkdir(parents=True,exist_ok=True)
    if a.stage=="report":
        report(p,a.sha256,a.output)
        return
    if a.stage=="export":
        from .conditioned_streaming_export import export_fp32
        ep=read(a.output/"endpoint.json")
        weights=model.load_weights(p,a.output/"attribution.pt",ep["checkpoint_sha256"],a.sha256,"cpu")
        peers=fader_null.peer_models(systems(p,"cpu"))
        export_fp32(peers,"second_pass",teacher_gain(p,"cpu"),a.onnx,dict(plan_sha256=a.sha256,checkpoint_sha256=ep["checkpoint_sha256"]),
                    attribution=(a.arm,weights[a.arm]))
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("Registered attribution GPU unavailable")
    configure(p["seed"],"cuda")
    if runtime("cuda")!=p["training_runtime"]:
        raise ValueError("Changed attribution runtime")
    children=systems(p,"cuda")
    if a.stage=="score":
        assess(p,a.sha256,a.output,children,a.panel)
    else:
        with record_lock(a.output/"fit.lock"):
            fit(p,a.sha256,a.output,children,a.stage=="replay")


if __name__=="__main__":
    main()
