"""Fit and verify matched activity-gated and ordinary source exchanges on the GPU."""
import argparse
from collections import defaultdict
import hashlib
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import activity_gated_exchange as bank, rate_shift_ensemble as ensemble, sample_phase_fir_training as prior
from .joint_teacher_training import configure,runtime
from .peer_readout_training import allowed,read,save,sha
from .solo_routing_catalogues import interval

SCHEMA="activity-gated-stem-exchange-v1"
SEED=20261453
START,STOP=prior.START,prior.STOP
ROLES=prior.ROLES
KINDS=("natural",)+tuple(s+"_"+k for s in ROLES[:3] for k in ("solo","absent"))
COMPARISONS=(("gated","original"),("ungated","original"),("gated","ungated"))
INCIDENCE=np.zeros((4,60),np.float64)
for number,(a,b) in enumerate(bank.PAIRS):
    INCIDENCE[a,10*number:10*number+10]=1.
    INCIDENCE[b,10*number:10*number+10]=-1.


def envelopes(stems):
    """Interpolate causal pair confidences from eight previously completed hops."""
    n=stems.shape[-1];h=bank.HOP
    y=F.pad(stems.double(),(0,-n%h))
    energy=y.reshape(4,2,-1,h).square().sum((1,3))
    previous=F.pad(energy,(bank.HISTORY,0)).unfold(1,bank.HISTORY,1)[:,:energy.shape[1]].sum(-1)
    fractions=previous/previous.sum(0,keepdim=True).clamp_min(1e-12*2*h*bank.HISTORY)
    v=((fractions-.005)/.045).clamp(0,1);v=v*v*(3.-2.*v)
    g=torch.stack([v[a]*v[b] for a,b in bank.PAIRS],dim=1)
    old=F.pad(g.T,(1,0))[:,:g.shape[0]].T
    frac=torch.arange(h,device=stems.device,dtype=torch.float64)[None,:,None]/h
    return (old[:,None,:]+(g-old)[:,None,:]*frac).reshape(-1,6)[:n]


def features(y,left,right):
    return torch.stack([y[source,:,left-lag:right-lag] for pair in bank.PAIRS for source in pair for lag in bank.LAGS],dim=-1).double()


def statistics(mix,original,goal,truth):
    if mix.device.type!="cuda":
        raise RuntimeError("Both exchange fits require CUDA")
    incidence=torch.from_numpy(INCIDENCE).to(mix.device)
    source_error=(original[...,START:STOP].double()-truth[...,START:STOP].double()).square().sum((1,2))
    mix_energy=mix[:,START:STOP].double().square().sum()
    norm=torch.maximum(source_error,.001*mix_energy).clamp_min(1e-12*2*(STOP-START))
    factors=incidence.T@(incidence/norm[:,None])
    gains=envelopes(original)
    g={a:torch.zeros((60,60),device=mix.device,dtype=torch.float64) for a in bank.ARMS}
    b={a:torch.zeros(60,device=mix.device,dtype=torch.float64) for a in bank.ARMS}
    for at in range(START,STOP,4096):
        end=min(at+4096,STOP);x=features(original,at,end)
        desired=(goal[...,at:end]-original[...,at:end].double()).permute(1,2,0).reshape(-1,4)
        gate=gains[at:end].repeat_interleave(10,-1)[None]
        for arm,values in (("ungated",x),("gated",x*gate)):
            z=values.reshape(-1,60)
            g[arm].add_((z.T@z)*factors,alpha=.25)
            cross=z.T@desired
            b[arm].add_((cross*incidence.T/norm).sum(1),alpha=.25)
    return {a:(g[a],b[a]) for a in bank.ARMS}


class Renderer(prior.Renderer):
    def interventions(self,item,*,training):
        data=self.material(item);truth=torch.stack([data[k] for k in ROLES])
        for kind in KINDS:
            allowed(self.plan)
            if kind=="natural":w,refs=data["mixture"],truth
            else:
                role,what=kind.split("_");j=ROLES.index(role);one=torch.zeros_like(truth);one[j]=truth[j]
                if what=="solo":w,refs=truth[j],one
                else:w,refs=data["mixture"]-truth[j],truth-one
            target=refs.to("cuda");source=w.numpy()
            if training and kind=="natural":
                views=ensemble.offline_views(source,self.render,("offset",))
                base=views["original"];goal=.75*torch.from_numpy(views["offset"]).to("cuda",torch.float64)+.25*target.double()
            else:
                base=ensemble.checked_render(source,self.render);goal=target.double() if training else None
            yield kind,w.to("cuda"),torch.from_numpy(base).to("cuda"),goal,target


@torch.inference_mode()
def fit(p,d,out,r,*,replay):
    rows=read(p["exchange_addresses"]["path"])["fit"];index=0;history=[]
    aggregate={a+"_gram":torch.zeros((60,60),device="cuda",dtype=torch.float64) for a in bank.ARMS}
    aggregate.update({a+"_cross":torch.zeros(60,device="cuda",dtype=torch.float64) for a in bank.ARMS})
    snapshot=out/"fit-state.npz"
    if snapshot.exists() and not replay:
        with np.load(snapshot,allow_pickle=False) as saved:
            assert saved["digest"].item()==d
            index=int(saved["index"]);history=saved["history"].tolist()
            if index!=len(history) or not 0<=index<=len(rows):raise ValueError("Invalid completed artist count")
            for k in aggregate:aggregate[k].copy_(torch.from_numpy(saved[k]).to("cuda"))
    for i,row in enumerate(rows):
        if i<index:continue
        commercial=row["root"]=="commercial_training";n=sum((v["root"]=="commercial_training")==commercial for v in rows)
        identity=hashlib.sha256()
        for item in row["clips"]:
            for kind,m,y,goal,truth in r.interventions(item,training=True):
                w=(.70 if kind=="natural" else .05)/(2*n*len(row["clips"]))
                for a,(g,b) in statistics(m,y,goal,truth).items():
                    aggregate[a+"_gram"].add_(g,alpha=w);aggregate[a+"_cross"].add_(b,alpha=w)
                    identity.update((prior.tensor_hash(g)+prior.tensor_hash(b)).encode())
        history.append(identity.hexdigest())
        if not replay:save(snapshot,prior.export_state(aggregate,i+1,d,history),binary=True)
        print("replay" if replay else "fit",i+1,row["artist"],flush=True)
    arms={}
    for a in bank.ARMS:
        g,b=aggregate[a+"_gram"],aggregate[a+"_cross"]
        lam=.002*g.diagonal().mean().clamp_min(1e-12);left=g+lam*torch.eye(60,device="cuda",dtype=torch.float64)
        w=torch.linalg.solve(left,b);err=((left@w-b).abs().max()/b.abs().max().clamp_min(1e-12)).item()
        if not torch.isfinite(w).all() or err>1e-9:raise ArithmeticError("Inaccurate CUDA exchange fit")
        arms[a]=dict(coefficients=w.cpu().tolist(),weights_sha256=prior.tensor_hash(w),gram_sha256=prior.tensor_hash(g),cross_sha256=prior.tensor_hash(b),
                     ridge=lam.item(),normal_equation_error=err)
    result=dict(schema=SCHEMA,plan_sha256=d,arms=arms,training_device="cuda:0",gpu_uuid=p["gpu_uuid"],analytic_fits=2,coefficients_per_arm=60,
                fit_artists=len(rows),fit_crops=sum(len(v["clips"]) for v in rows),artist_history=history)
    ep=out/"endpoint.json"
    if replay:
        if result!=read(ep):raise ArithmeticError("Reconstructed CUDA endpoint differs")
        save(out/"recovery-verification.json",dict(plan_sha256=d,endpoint_sha256=sha(ep),exact_cuda_replay=True,fit_artists=len(rows)))
    elif ep.is_file():
        if result!=read(ep):raise ArithmeticError("Existing fitted endpoint differs")
    else:save(ep,result)


def predict(m,y,w,arm,*,start=START,stop=STOP):
    gains=envelopes(y) if arm=="gated" else None
    incidence=torch.from_numpy(INCIDENCE[:,::10]).to(y.device)
    out=torch.empty((4,2,stop-start),dtype=torch.float32,device=y.device)
    for at in range(start,stop,4096):
        end=min(stop,at+4096);x=features(y,at,end)
        moves=(x.reshape(2,end-at,6,10)*w.reshape(1,1,6,10)).sum(-1)
        if gains is not None:moves=moves*gains[at:end][None]
        delta=(moves@incidence.T).permute(2,0,1)
        out[:3,:,at-start:end-start]=(y[:3,:,at:end].double()+delta[:3]).float()
    out[3]=m[:,start:stop]-((out[0]+out[1])+out[2])
    return out


@torch.inference_mode()
def score(p,d,out,renderer):
    ep=out/"endpoint.json";state=read(ep);digest=sha(ep)
    if read(out/"recovery-verification.json")["endpoint_sha256"]!=digest or state["plan_sha256"]!=d:raise ValueError("Unverified fit")
    weights={a:torch.tensor(state["arms"][a]["coefficients"],device="cuda",dtype=torch.float64) for a in bank.ARMS}
    for domain,items in read(p["exchange_addresses"]["path"])["held"].items():
        folder=out/domain;folder.mkdir(exist_ok=True)
        for i,item in enumerate(items):
            allowed(p);f=folder/f"{i:03}.json";identity=dict(plan_sha256=d,endpoint_sha256=digest,item=item,score_device="cuda:0")
            if f.is_file():
                if any(read(f)[k]!=v for k,v in identity.items()):raise ValueError("Changed registered held artist")
                continue
            cuts=[]
            for at in item["offsets"]:
                views={}
                for kind,m,y,_,truth in renderer.interventions(item|{"offset":at},training=False):
                    vals={"original":y[...,START:STOP],**{a:predict(m,y,w,a) for a,w in weights.items()}}
                    x=m[:,START:STOP];target=truth[...,START:STOP].double()
                    if any(not torch.isfinite(z).all() or not torch.equal(z[3],x-((z[0]+z[1])+z[2])) for z in vals.values()):raise ArithmeticError("Invalid rendered exchange")
                    views[kind]=dict(frames=STOP-START,mix_energy=x.double().square().sum().item(),target_energy=target.square().sum((1,2)).tolist(),
                        errors={a:(z.double()-target).square().sum((1,2)).tolist() for a,z in vals.items()},
                        hashes={a:prior.tensor_hash(z) for a,z in vals.items()},exact_residual=True)
                cuts.append(dict(offset=at,views=views))
            save(f,identity|dict(cuts=cuts));print(domain,i+1,item["artist"],flush=True)


def artist(cuts,a,b):
    result={}
    natural=[v["views"]["natural"] for v in cuts]
    power=sum(v["mix_energy"] for v in natural);floor=max(1e-24,power*1e-8)
    for i,name in enumerate(ROLES):
        signal=sum(v["target_energy"][i] for v in natural)
        before=sum(v["errors"][b][i] for v in natural);after=sum(v["errors"][a][i] for v in natural)
        result[name]=float(10*np.log10((before+floor)/(after+floor))) if power>1e-8 and signal>=1e-5*power else None
    whole=[result[k] for k in ROLES]
    result["four_stems"]=None if None in whole else float(np.mean(whole))
    for kind in KINDS[1:]:
        i=ROLES.index(kind.split("_")[0]);views=[v["views"][kind] for v in cuts]
        mix=sum(v["mix_energy"] for v in views);truth=sum(v["target_energy"][i] for v in views);floor=max(1e-24,1e-8*mix)
        before=sum(v["errors"][b][i] for v in views);after=sum(v["errors"][a][i] for v in views)
        result[kind]=float(10*np.log10((before+floor)/(after+floor))) if mix>1e-8 and (kind.endswith("absent") or truth>=1e-5*mix) else None
    guards=[result[k] for k in ("vocals_solo","vocals_absent")]
    result["vocals_interventions"]=None if None in guards else float(np.mean(guards))
    return result


def report(p,d,out):
    held=read(p["exchange_addresses"]["path"])["held"];panels={};criteria={};files={}
    for domain,items in held.items():
        docs=[]
        for i,item in enumerate(items):
            f=out/domain/f"{i:03}.json";doc=read(f)
            if doc["item"]!=item or doc["plan_sha256"]!=d or doc["endpoint_sha256"]!=sha(out/"endpoint.json") or item["offsets"]!=[v["offset"] for v in doc["cuts"]]:raise ValueError("Incomplete held results")
            docs.append(doc);files[domain+"/"+f.name]=sha(f)
        table={}
        for a,b in COMPARISONS:
            grouped=defaultdict(list)
            for doc in docs:grouped[doc["item"]["root"]].append(artist(doc["cuts"],a,b))
            keys=next(iter(grouped.values()))[0]
            table[a+"_vs_"+b]={k:interval({g:[v[k] for v in vals if v[k] is not None] for g,vals in grouped.items()},SEED,domain=="studio") for k in keys}
        base=table["gated_vs_original"];ctrl=table["gated_vs_ungated"]
        enough=min(sum(v["artists"].values()) for m in (base,ctrl) for v in m.values())>=20
        criteria[domain]=dict(coverage=enough,four=enough and base["four_stems"]["mean"]>=.010 and base["four_stems"]["ci95"][0]>0,
            vocals_other=enough and all(base[k]["mean"]>=0 for k in ("vocals","other")),
            rhythm=enough and all(base[k]["mean"]>=-.005 for k in ("drums","bass")),
            guards=enough and all(base[k]["mean"]>=-.050 for k in KINDS[1:]),control_four=enough and ctrl["four_stems"]["mean"]>=-.010,
            guard_benefit=enough and all(ctrl[k]["mean"]>=0 for k in ("vocals_solo","vocals_absent")) and ctrl["vocals_interventions"]["ci95"][0]>0)
        panels[domain]=table
    save(out/"result.json",dict(plan_sha256=d,endpoint_sha256=sha(out/"endpoint.json"),panels=panels,criteria=criteria,files=files,
         qualifies=all(all(v.values()) for v in criteria.values()),fit_device="cuda:0",analytic_fits=2,optimizer_updates=0))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("mode",choices=("fit","replay","score","report"))
    for key in ("plan","output"):parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--sha256",required=True);a=parser.parse_args();p=read(a.plan);rule=p["objective"]
    if (p["schema"]!=SCHEMA or sha(a.plan)!=a.sha256 or p["fit_device"]!="cuda" or
        (rule["seed"],rule["lags"],rule["history_hops"],rule["activity_low"],rule["activity_high"],rule["view_weights"],rule["error_floor"],rule["ridge_fraction"])
        !=(SEED,list(bank.LAGS),8,.005,.05,[.7]+[.05]*6,.001,.002) or any(sha(k)!=v for k,v in (p["source_bindings"]|p["input_bindings"]).items())):
        raise ValueError("Changed registered activity-gated fit")
    allowed(p)
    if a.mode=="report":
        report(p,a.sha256,a.output);return
    if os.environ["CUDA_VISIBLE_DEVICES"]!=p["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError("Registered GPU unavailable")
    configure(SEED,"cuda")
    if runtime("cuda")!=p["training_runtime"]:raise RuntimeError("Registered GPU environment changed")
    renderer=Renderer(p)
    if a.mode=="score":score(p,a.sha256,a.output,renderer)
    else:fit(p,a.sha256,a.output,renderer,replay=a.mode=="replay")


if __name__=="__main__":main()
