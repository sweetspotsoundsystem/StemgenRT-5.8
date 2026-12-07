"""Fit two vocal re-separation models and compare them on full songs and isolated instruments."""
import argparse
import os
from pathlib import Path

import numpy as np
import torch

from . import checkpoint,data,drum_conditioned_bass as cascade,drum_conditioned_training as source,fader_null
from . import instrument_conditioned_vocals as model
from .bandwise_drum_blend import teacher_gain
from .joint_residual_training import check_track,read_audio
from .joint_teacher_training import configure,runtime
from .peer_readout_training import allowed,read,record_lock,save,sha
from .vocal_symmetry_training import systems


def views(media,guards):
    mix=[media["mixture"]];truth={k:[media[k]] for k in fader_null.SOURCES}
    if guards:
        for source_name in ("vocals","bass"):
            stem=media[source_name];mix.extend((stem,media["mixture"]-stem))
            for k in truth:
                actual=media[k];zero=torch.zeros_like(actual)
                truth[k].extend((actual,zero) if k==source_name else (zero,actual))
    return torch.stack(mix),{k:torch.stack(values) for k,values in truth.items()}


@torch.inference_mode()
def measure(peers,mix,truth,start,bass_gain,device,weights=None):
    return score_signals(model.signals(peers,mix,device,bass_gain),mix,truth,start,device,weights)


@torch.inference_mode()
def score_signals(outputs,mix,truth,start,device,weights=None,*,vocal_outputs=None):
    drums,original,bass,voice,moves=outputs
    zero=lambda *shape:torch.zeros(*shape,device=device,dtype=torch.float64)
    signal=zero(len(mix),4);mass=zero(len(mix))
    roles=tuple(vocal_outputs) if vocal_outputs is not None else tuple(weights or {})
    errors={k:zero(len(mix),4) for k in ("parent","teacher",*roles)}
    closures=dict.fromkeys(errors,0.)
    moments={k:zero(len(mix),3) for k in moves}
    for left in range(start,mix.shape[-1],cascade.BLOCK):
        sl=slice(left,left+cascade.BLOCK)
        m,d,b0,b,v=[x[...,sl].to(device) for x in (mix,drums,original,bass,voice)]
        refs=torch.stack([truth[k][...,sl].to(device) for k in fader_null.SOURCES],1).double()
        signal+=refs.square().sum((2,3));mass+=m.double().square().sum((1,2))
        for arm in errors:
            chosen=b0 if arm=="parent" else b
            if vocal_outputs is not None and arm in vocal_outputs:
                vout=vocal_outputs[arm][...,sl].to(device)
            else:
                vout=v+weights[arm].float()*moves[arm][...,sl].to(device) if weights is not None and arm in weights else v
            out=torch.stack((d,chosen,vout,m-((d+chosen)+vout)),1).double()
            err=out-refs;errors[arm]+=err.square().sum((2,3))
            closures[arm]=max(closures[arm],float((out.sum(1)-m).abs().max()))
            if arm=="teacher" and weights is None:
                for role,delta in moves.items():
                    shift=delta[...,sl].to(device).double()
                    moments[role]+=torch.stack((shift.square().sum((1,2)),(shift*err[:,2]).sum((1,2)),(shift*err[:,3]).sum((1,2))),1)
    if max(closures.values())>2e-6:raise ArithmeticError("Vocal correction lost mixture closure")
    return [dict(frames=mix.shape[-1]-start,mix_energy=float(mass[i]),signal=signal[i].tolist(),
        errors={k:v[i].tolist() for k,v in errors.items()},closure=dict(closures),
        **({"moments":{k:v[i].tolist() for k,v in moments.items()}} if weights is None else {})) for i in range(len(mix))]


def fit(p,digest,out,children,replay):
    peers=fader_null.peer_models(children);device=next(peers.parameters()).device
    if device.type!="cuda":raise RuntimeError("Fit the vocal calibration on the registered GPU")
    gain=teacher_gain(p,device)
    tensor=lambda values:torch.tensor(values,dtype=torch.float64,device=device)
    linear=tensor([0.,0.]);curvature=torch.zeros_like(linear)
    folder=out/"artists";folder.mkdir(exist_ok=True);seen=set();files={}
    for i,item in enumerate(p["fit"]):
        allowed(p);track=children[0][item["id"]];check_track(track,item);f=folder/f"{i:03}.json"
        if not f.is_file():
            if replay:raise ValueError("Missing vocal fitting artist")
            rows=[]
            for j,passage in enumerate(item["passages"]):
                allowed(p);at=passage["offset"];controls=j in (0,len(item["passages"])-1)
                mixes,refs=views(read_audio(track,at,p,seen),controls)
                measured=measure(peers,mixes,refs,p["warmup_samples"],gain,device)
                rows.extend(dict(kind=k,offset=at,**v) for k,v in zip(model.KINDS if controls else ("ordinary",),measured,strict=True))
            save(f,dict(plan_sha256=digest,item=item,device=str(device),rows=rows))
        doc=read(f)
        if doc["item"]!=item or doc["plan_sha256"]!=digest or doc["device"]!=str(device):raise ValueError("Changed vocal calibration artist")
        for kind,fraction in zip(model.KINDS,model.PROPORTIONS,strict=True):
            rows=[r for r in doc["rows"] if r["kind"]==kind]
            if len(rows)!=(8 if kind=="ordinary" else 2):raise ValueError("Incomplete instrumental artist")
            floor=(tensor([r["mix_energy"] for r in rows]).sum()*1e-4).clamp_min(1e-12)
            errs=tensor([r["errors"]["teacher"] for r in rows]).sum(0)
            wv=.8/errs[2].maximum(floor);wo=.2/errs[3].maximum(floor)
            for j,role in enumerate(model.ARMS):
                sq,voice,other=tensor([r["moments"][role] for r in rows]).sum(0)
                linear[j]+=fraction*(wv*voice-wo*other)/len(p["fit"])
                curvature[j]+=fraction*(wv+wo)*sq/len(p["fit"])
        files[f.name]=sha(f);print("fit",i+1,item["artist"],flush=True)
    allowed(p);result=cascade.limited_gain(linear,curvature)
    weights={k:result[i].cpu() for i,k in enumerate(model.ARMS)};state=checkpoint.state_sha256(weights)
    path=out/"vocals.pt"
    if path.exists() or replay:
        old=torch.load(path,map_location="cpu",weights_only=True)
        if old["plan_sha256"]!=digest or old["files"]!=files or old["state_sha256"]!=state:raise ValueError("Recovered vocal calibration differs")
    else:
        checkpoint._atomic_save(path,dict(schema=model.SCHEMA,device=str(device),plan_sha256=digest,peers=p["peers"],teacher=p["teacher"],files=files,weights=weights,state_sha256=state))
    ep=out/"endpoint.json"
    end=dict(plan_sha256=digest,checkpoint_sha256=sha(path),files=files,weights={k:float(w) for k,w in weights.items()},state_sha256=state,global_gain=gain,
             linear=linear.tolist(),quadratic=curvature.tolist(),device=str(device))
    if replay:
        if read(ep)!=end:raise ArithmeticError("Vocal calibration replay changed the fitted state")
        save(out/"recovery-verification.json",dict(plan_sha256=digest,endpoint_sha256=sha(ep),identical_coefficients=True,device=str(device)))
    else:save(ep,end)
    print(end["weights"],flush=True)


def assess(p,digest,out,children,label):
    peers=fader_null.peer_models(children);device=next(peers.parameters()).device
    ep=out/"endpoint.json";e=read(ep)
    weights=model.load_weights(p,out/"vocals.pt",e["checkpoint_sha256"],digest,device);gain=teacher_gain(p,device)
    score_panel(p,digest,out,children,label,device,lambda m,r,s:measure(peers,m,r,s,gain,device,weights))


def score_panel(p,digest,out,children,label,device,evaluate,*,interventions=views,kinds=model.KINDS):
    ep=out/"endpoint.json"
    tracks=children[0]
    if label=="development":
        ref=p["valid"];manifest=data.load_manifest(ref["path"],expected_split="valid",expected_sha256=ref["sha256"],verify_audio_hashes=False)
        tracks={t.track_id:t for t in manifest.tracks}
    folder=out/label;folder.mkdir(exist_ok=True)
    for i,item in enumerate(p[label]):
        allowed(p);f=folder/f"{i:03}.json";identity=dict(item=item,plan_sha256=digest,endpoint_sha256=sha(ep),device=str(device))
        with record_lock(f.with_suffix(".lock")):
            if f.is_file():
                if any(read(f)[k]!=v for k,v in identity.items()):raise ValueError("Changed vocal full-song score")
                continue
            track=tracks[item["id"]];check_track(track,item);media=source.recording(track)
            whole,=evaluate(media["mixture"][None],{k:media[k][None] for k in fader_null.SOURCES},0);guards=[]
            for at in (item["offsets"][0],item["offsets"][-1]):
                allowed(p);n=p["warmup_samples"]+p["scored_samples"];mixes,refs=interventions({k:v[...,at:at+n] for k,v in media.items()},True)
                vals=evaluate(mixes[1:],{k:v[1:] for k,v in refs.items()},p["warmup_samples"])
                guards.append(dict(offset=at,**dict(zip(kinds[1:],vals,strict=True))))
            save(f,identity|dict(song=whole,guards=guards,media_sha256={k:track.files[k].sha256 for k in media}))
            del media,mixes,refs
        print(label,i+1,item["artist"],flush=True)


def artist(doc,arm,baseline):
    import math
    w=doc["song"];db=lambda a,b:10*math.log10(max(1e-24,a)/max(1e-24,b))
    metrics={s:(db(w["errors"][baseline][i],w["errors"][arm][i]) if w["signal"][i]>2e-5*w["frames"] else None) for i,s in enumerate(fader_null.SOURCES)}
    metrics["four_stems"]=float(np.mean(list(metrics.values()))) if all(x is not None for x in metrics.values()) else None
    for kind in model.KINDS[1:]:
        rows=[g[kind] for g in doc["guards"] if g[kind]["mix_energy"]>2e-5*g[kind]["frames"]]
        metrics[kind]=db(*(math.fsum(v["errors"][a][2] for v in rows) for a in (baseline,arm))) if rows else None
    return metrics


def summarize(docs,arm,baseline,seed,*,artist_metric=artist):
    rows=[(doc["item"]["root"],artist_metric(doc,arm,baseline)) for doc in docs]
    tables={};roots=sorted({k for k,_ in rows})
    for key in rows[0][1]:
        groups={k:np.array([v[key] for lab,v in rows if lab==k and v[key] is not None]) for k in roots}
        counts={k:len(v) for k,v in groups.items()}
        if min(counts.values())==0:
            tables[key]=dict(mean=None,artists=counts,by_corpus={},ci95=[None,None],ci975=[None,None]);continue
        rng=np.random.default_rng(seed);samples=[v[rng.integers(0,len(v),(20000,len(v)))].mean(1) for v in groups.values()]
        lo,l,h,hi=np.quantile(np.mean(samples,axis=0),[.0125,.025,.975,.9875]).tolist()
        means={k:float(v.mean()) for k,v in groups.items()}
        tables[key]=dict(mean=float(np.mean(list(means.values()))),artists=counts,by_corpus=means,ci95=[l,h],ci975=[lo,hi])
    return tables


def decide(table,development):
    def ge(key,value):return table[key]["mean"] is not None and table[key]["mean"]>=value
    return dict(vocals=ge("vocals",.10) and table["vocals"]["ci975"][0]>0,other=ge("other",-.02),four=ge("four_stems",.02),
        isolated=ge("vocal_solo",-.10),absent=ge("vocal_absent",-.10),voice_on_bass=ge("bass_solo",-.10),
        previous_bass=table["bass"]["mean"] is not None and abs(table["bass"]["mean"])<=1e-5,development=development is not None and development>=0)


def report(p,digest,out):
    ep=out/"endpoint.json";e=read(ep);files,panels,coverage={},{},{}
    if e["plan_sha256"]!=digest or e["checkpoint_sha256"]!=sha(out/"vocals.pt"):raise ValueError("Changed vocal endpoint")
    pairs=tuple((a,b) for a in model.ARMS for b in ("parent","teacher"))+(("remove_drums_bass","remove_drums"),("teacher","parent"))
    for label in ("development","transfer"):
        docs=[]
        for i,item in enumerate(p[label]):
            f=out/label/f"{i:03}.json";row=read(f)
            if row["item"]!=item or row["plan_sha256"]!=digest or row["endpoint_sha256"]!=sha(ep) or row["device"]!="cuda:0":raise ValueError("Missing vocal held recording")
            files[label+"/"+f.name]=sha(f);docs.append(row)
        panels[label]={a+"_vs_"+b:summarize(docs,a,b,p["seed"]) for a,b in pairs}
        coverage[label]=dict(songs=len(docs),frames=sum(r["song"]["frames"] for r in docs))
    criteria={a:decide(panels["transfer"][a+"_vs_teacher"],panels["development"][a+"_vs_teacher"]["vocals"]["mean"]) for a in model.ARMS}
    passed={k:all(v.values()) for k,v in criteria.items()}
    lower=panels["transfer"]["remove_drums_bass_vs_remove_drums"]["vocals"]["ci95"][0]
    save(out/"result.json",dict(plan_sha256=digest,endpoint_sha256=sha(ep),panels=panels,coverage=coverage,files=files,
            criteria=criteria,qualified_arms=passed,qualifies=any(passed.values()),bass_removal_benefit=lower is not None and lower>0,fit_device=e["device"]))
    print(passed,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("stage",choices=("fit","replay","score","report"))
    cli.add_argument("--panel",choices=("development","transfer"));cli.add_argument("--plan",type=Path,required=True);cli.add_argument("--sha256",required=True);cli.add_argument("--output",type=Path,required=True)
    a=cli.parse_args();p=read(a.plan)
    if sha(a.plan)!=a.sha256 or p["schema"]!=model.SCHEMA or (a.stage=="score")!=(a.panel is not None) or any(sha(f)!=h for f,h in (p["source_bindings"]|p["input_bindings"]).items()):
        raise ValueError("Changed instrument-conditioned training plan")
    allowed(p);a.output.mkdir(exist_ok=True,parents=True)
    if a.stage=="report":report(p,a.sha256,a.output);return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"] or torch.cuda.device_count()!=1 or not torch.cuda.is_available():raise RuntimeError("Registered CUDA device unavailable")
    configure(p["seed"],"cuda")
    if runtime("cuda")!=p["training_runtime"]:raise RuntimeError("Changed training environment")
    children=systems(p,"cuda")
    if a.stage=="score":assess(p,a.sha256,a.output,children,a.panel)
    else:
        with record_lock(a.output/"fit.lock"):fit(p,a.sha256,a.output,children,a.stage=="replay")


if __name__=="__main__":main()
