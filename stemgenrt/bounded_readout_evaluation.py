"""Measure the bounded readouts on real stereo waveforms and verify their per-hop budgets."""
import numpy as np
import torch
from . import bass_vocal_coupling as waves,bounded_readout as method,data
from .bass_vocal_evaluation import METRICS,effects
from .bass_vocal_training import parent_pair
from .joint_residual_training import check_track,read_audio
from .mask_teacher_training import render
from .peer_readout_training import allowed,read,record_lock,save,sha

PAIRS=(("subband","parent"),("shared","parent"),("subband","shared"))


def excess(mix,original,predicted):
    b=torch.stack(original).double().unflatten(-1,(-1,128))
    y=torch.stack(predicted).double().unflatten(-1,(-1,128))
    x=mix.double().unflatten(-1,(-1,128))
    if not torch.equal(y[...,0],b[...,0]) or not torch.equal(y[...,-1],b[...,-1]):
        raise ArithmeticError("Readout changed a hop boundary sample")
    norm=lambda tensor:tensor.square().sum((2,4)).sqrt()
    limit=torch.minimum(method.SOLO_LIMIT*norm(x-b),method.ABSENT_LIMIT*norm(b))
    scale=torch.maximum(norm(x.unsqueeze(0)),norm(b)).clamp_min(1e-10)
    worst=float(((norm(y-b)-limit)/scale).max())
    if worst>2e-6:raise ArithmeticError("A real source correction exceeded its per-hop error budget")
    return worst


@torch.inference_mode()
def measure(p,models,pair,readouts,track,item,seen,*,roles=method.RECIPE.arms,history_samples=0,extended_parents=None,outputs_for_audio=None):
    check_track(track,item);w=p["warmup_samples"];device=next(pair.parameters()).device
    errors=torch.zeros(3,10,dtype=torch.float64,device=device);sig=torch.zeros(8,dtype=torch.float64,device=device)
    active=torch.zeros(3,dtype=torch.int64,device=device);window=torch.hann_window(2048,periodic=True,dtype=torch.float64,device=device);peak=0.
    for at in item["offsets"]:
        allowed(p);media=read_audio(track,at,p,seen);m,b,v,o=(media[k].to(device) for k in ("mixture","bass","vocals","other"))
        audio=torch.stack((m,b+.25*(m-b),b,v,m-b,m-v));mix=audio[...,w:]
        truth=torch.stack((b,v,o,.25*o,b,v,torch.zeros_like(b),torch.zeros_like(v)))[...,w:].double()
        power=truth.square().sum((1,2));power[6:]=mix[4:].double().square().sum((1,2));sig+=power
        active+=truth[:3,:,:176400].reshape(3,2,4,44100).square().mean((1,3)).ge(1e-5).sum(1)
        if outputs_for_audio is not None:
            drums,base,all_outputs=outputs_for_audio(models,audio,w,readouts)
        elif extended_parents is None:
            drums=render(models[2],audio,w);base=waves.emit(pair,audio,w)
            past=(audio[...,w-history_samples:w],) if history_samples else ()
            all_outputs=[base,*[head(mix,drums,*base,*past) for head in readouts]]
        else:
            extended=extended_parents(models,audio,w)
            physical,drums,bass,vocals=extended[...,history_samples:].unbind(1)
            if not torch.equal(physical,mix):
                raise ValueError("The spectral scoring history changed the physical mixture")
            base=(bass,vocals)
            history=extended[...,:history_samples]
            all_outputs=[base,*[head(mix,drums,*base,history)[:2] for head in readouts]]
        for i,(bb,vv) in enumerate(all_outputs):
            if i:peak=max(peak,excess(mix,base,(bb,vv)))
            other=mix[:2]-((drums[:2]+bb[:2])+vv[:2])
            out=torch.stack((bb[0],vv[0],other[0],other[1],bb[2],vv[3],bb[4],vv[5]))
            err=out.double()-truth;errors[i,:8]+=err.square().sum((1,2));res=err[2]
            errors[i,8]+=(res[:,128::128]-res[:,127:-1:128]).square().sum()
            errors[i,9]+=torch.fft.rfft(res.unfold(-1,2048,1024)*window)[...,186:].abs().square().sum()
    return {"errors":errors.tolist(),"signal":sig.tolist(),"active":active.tolist(),"roles":["parent",*roles],"max_normalized_cap_excess":peak}


def collect(p,digest,out,models,panel):
    endpoint=out/"endpoint.json";end=read(endpoint);saved=out/"paired.pt";h=sha(endpoint)
    if end["plan_sha256"]!=digest or end["checkpoint_sha256"]!=sha(saved):raise ValueError("Require both sealed GPU fits")
    heads=[method.deploy(saved,end["checkpoint_sha256"],k,p["peers"]).to("cuda") for k in method.RECIPE.arms]
    tracks=models[0];pair=parent_pair(models)
    if panel=="development":
        ref=p["valid"];v=data.load_manifest(ref["path"],expected_split="valid",expected_sha256=ref["sha256"],verify_audio_hashes=False)
        tracks={t.track_id:t for t in v.tracks}
    folder=out/panel/"cuda";folder.mkdir(exist_ok=True,parents=True);seen=set()
    for i,item in enumerate(p[panel]):
        allowed(p);f=folder/f"{i:03d}.json";ident=dict(item,plan_sha256=digest,endpoint_sha256=h,device="cuda")
        with record_lock(f.with_suffix(".lock")):
            if f.exists():
                if any(read(f).get(k)!=v for k,v in ident.items()):raise ValueError("Different bounded endpoint or recording")
            else:save(f,ident|measure(p,models,pair,heads,tracks[item["id"]],item,seen))
        print(panel,i+1,item["artist"],flush=True)


def report(p,digest,out,*,pairs=PAIRS,candidate="subband",control="shared",prior=None):
    h=sha(out/"endpoint.json");files={};panels={}
    for panel in ("transfer","development","fresh"):
        rows=[]
        for i,item in enumerate(p[panel]):
            f=out/panel/"cuda"/f"{i:03d}.json";r=read(f)
            if any(r.get(k)!=v for k,v in dict(item,plan_sha256=digest,endpoint_sha256=h,device="cuda").items()):raise ValueError("Bounded artist identity differs")
            files[panel+"/"+f.name]=sha(f)
            if min(r["active"])>0:rows.append(r)
        pools={k:np.flatnonzero([r["root"]==k for r in rows]) for k in sorted({v["root"] for v in p[panel]})};counts={k:len(ix) for k,ix in pools.items()}
        checks={"coverage":min(counts.values())>=(8 if panel=="transfer" else 10 if panel=="development" else 1) and (panel!="fresh" or len(rows)>=8)}
        contrasts={}
        if min(counts.values()):
            rng=np.random.default_rng(p["seed"]);indices=np.column_stack([rng.choice(ix,(20000,len(ix))) for ix in pools.values()])
            for a,b in pairs:
                v=np.array([effects(r,a,b) for r in rows]);summary=np.c_[v[:,:3],v[:,:3].mean(1)]
                contrasts[a+"_minus_"+b]={"mean_db":v.mean(0).tolist(),"per_corpus":{k:v[ix].mean(0).tolist() for k,ix in pools.items()},
                        "ci95_bass_vocal_other_joint":np.quantile(summary[indices].mean(1),[.025,.975],axis=0).tolist()}
            e=contrasts[candidate+"_minus_parent"];m=e["mean_db"];matched=contrasts[candidate+"_minus_"+control]
            checks.update(ordinary=min(m[:3])>0 and (panel!="transfer" or (m[0]+m[1])/2>=.04 and m[2]>=.03),
                  quiet=m[3]>=-.05,isolated=min(m[4:6])>=-.10,absent=max(m[6:8])<=.25,boundary_high=max(m[8:])<=.10)
            if panel!="fresh":
                checks.update(confidence=min(e["ci95_bass_vocal_other_joint"][0][2:])>0,per_corpus=all(sum(x[:3])>0 for x in e["per_corpus"].values()),
                    matched=matched["mean_db"][2]>0 and matched["ci95_bass_vocal_other_joint"][0][3]>0)
                if prior is not None:
                    previous=contrasts[candidate+"_minus_"+prior]
                    checks["previous_model"]=previous["mean_db"][2]>0 and previous["ci95_bass_vocal_other_joint"][0][3]>0
        panels[panel]={"active":len(rows),"counts":counts,"effects":contrasts,"checks":checks}
    passed=all(v["effects"] and all(v["checks"].values()) for v in panels.values())
    save(out/"result-cuda.json",dict(plan_sha256=digest,endpoint_sha256=h,device="cuda",metrics=list(METRICS),files=files,panels=panels,qualifies={candidate:bool(passed)}))
