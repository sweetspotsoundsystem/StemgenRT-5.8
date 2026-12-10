"""Fit same-song backing transfer to recorded Vocal and Other sources on CUDA."""
import argparse
from collections import defaultdict
import hashlib
import os
from pathlib import Path

import numpy as np
import torch

from . import activity_gated_exchange_training as earlier
from . import ni_stem_audio, repeated_backing_vocals as fusion, rate_shift_ensemble as released_engine, solo_routing_catalogues as recordings
from .joint_residual_training import check_track, read_audio
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, save, sha
from .solo_routing_catalogues import interval

SCHEMA="repeated-backing-vocal-transfer-v1"
SEED=20261519
SIZE,START,STOP=1048576,120832,927744
ROLES,KINDS=earlier.ROLES,earlier.KINDS
PAIRS=(("matched","released"),("energy","released"),("matched","energy"))
tensor_hash=earlier.prior.tensor_hash


class Renderer(earlier.Renderer):
    def material(self,item):
        if "files" in item:
            if self.cached_id!=item["id"]:
                self.cached=None;self.cached=recordings.material(item,"stems");self.cached_id=item["id"]
            at=item["offset"];media={k:v[:,at:at+SIZE].contiguous() for k,v in self.cached.items()}
        elif item["root"]=="commercial_training" or "path" in item:
            row=item if "path" in item else self.commercial[item["id"]]
            if row["id"]!=self.cached_id:
                self.cached=None
                self.cached,_=ni_stem_audio.decode(row["path"],row["source_sha256"],expected_frames=row["stream_frames"])
                self.cached_id=row["id"]
            at=item["offset"]
            media={k:v[:,at:at+SIZE].contiguous() for k,v in self.cached.items()}
        else:
            track=self.tracks[item["id"]];check_track(track,item)
            media=read_audio(track,item["offset"],self.plan|{"warmup_samples":0,"scored_samples":SIZE},self.seen)
        if any(v.shape!=(2,SIZE) for v in media.values()):
            raise ValueError("Incomplete forward and backward context")
        return media

    def cases(self,item):
        data=self.material(item)
        truth=torch.stack([data[k] for k in ROLES])
        for kind in KINDS:
            allowed(self.plan)
            if kind=="natural":
                wave,physical=data["mixture"],truth
            else:
                role,mode=kind.split("_");i=ROLES.index(role)
                isolated=torch.zeros_like(truth);isolated[i]=truth[i]
                wave,physical=(truth[i],isolated) if mode=="solo" else (data["mixture"]-truth[i],truth-isolated)
            base=released_engine.offline_views(wave.numpy(),self.render,("offset",))["offset"]
            yield kind,wave.to("cuda"),physical.to("cuda"),torch.from_numpy(base).to("cuda")


def equations(mix,truth,released):
    if mix.device.type!="cuda":
        raise RuntimeError("Backing transfer fitting requires CUDA")
    sl=slice(START,STOP);desired=truth[2:4,:,sl].double()-released[2:4,:,sl].double()
    den=torch.maximum(desired.square().sum((1,2)),.001*mix[:,sl].double().square().sum()).clamp_min(2e-12*(STOP-START))
    analysis=fusion.Passages(released);out={}
    for arm in fusion.ARMS:
        features,_=analysis.corrections(arm)
        z=features[...,sl].reshape(6,-1)
        gram=(z@z.T)*((1/den[0]+1/den[1])*.5)
        b=z@(desired[0]/den[0]-desired[1]/den[1]).flatten()*.5
        out[arm]=gram,b
    return out


def solve(g,b):
    if g.device.type!="cuda" or b.device!=g.device or g.shape!=(6,6) or b.shape!=(6,):
        raise RuntimeError("The bounded six-gain fit requires CUDA")
    eye=torch.eye(6,device=g.device,dtype=torch.float64);ridge=.001*g.diagonal().mean().clamp_min(1e-12)
    left=g+ridge*eye;scale=left.abs().max().clamp_min(1e-12)
    digits=torch.tensor([3**k for k in range(6)],device=g.device)
    status=(torch.arange(3**6,device=g.device)[:,None]//digits)%3
    free=status==1;matrix=torch.where(free[:,:,None],left[None],eye[None])
    rhs=torch.where(free,b[None],(status==2).double())
    values,info=torch.linalg.solve_ex(matrix,rhs.unsqueeze(-1),check_errors=False);values=values.squeeze(-1)
    grad=values@left.T-b;res=(values-(values-grad/scale).clamp(0,1)).abs().amax(1)
    good=(info==0)&torch.isfinite(values).all(1)&(res<=2e-10)
    if not good.any():raise ArithmeticError("No feasible stationary backing gain vector")
    objective=.5*(values*(values@left.T)).sum(1)-(values*b).sum(1)
    w=values[torch.where(good,objective,torch.inf).argmin()].clamp(0,1).clone()
    kkt=(w-(w-(left@w-b)/scale).clamp(0,1)).abs().max().item()
    if kkt>1e-8:raise ArithmeticError("Inaccurate bounded backing fit")
    return w,ridge.item(),kkt


def estimate(m,base,change,start=START,stop=STOP):
    d,b=base[0,:,start:stop],base[1,:,start:stop];v=(base[2,:,start:stop].double()+change[0,:,start:stop]).float()
    return torch.stack((d,b,v,m[:,start:stop]-((d+b)+v)))


@torch.inference_mode()
def fit(p,d,out,renderer,*,replay):
    artists=read(p["backing_addresses"]["path"])["fit"]
    acc={a+suffix:torch.zeros(shape,device="cuda",dtype=torch.float64) for a in fusion.ARMS for suffix,shape in (("_gram",(6,6)),("_cross",(6,)))}
    snapshot=out/"fit-state.npz";history=[];index=0
    if snapshot.exists() and not replay:
        with np.load(snapshot,allow_pickle=False) as saved:
            index=int(saved["index"]);history=saved["history"].tolist()
            if saved["digest"].item()!=d or len(history)!=index or not 0<=index<=len(artists):raise ValueError("Unrecognized completed training artists")
            for k in acc:acc[k].copy_(torch.from_numpy(saved[k]).to("cuda"))
    for i,row in enumerate(artists):
        if i<index:continue
        group=row["root"]=="commercial_training";count=sum((r["root"]=="commercial_training")==group for r in artists)
        h=hashlib.sha256()
        for item in row["clips"]:
            for kind,m,t,release in renderer.cases(item):
                w=(.70 if kind=="natural" else .05)/(2*count*len(row["clips"]))
                for a,(g,b) in equations(m,t,release).items():
                    acc[a+"_gram"].add_(g,alpha=w);acc[a+"_cross"].add_(b,alpha=w)
                    h.update((tensor_hash(g)+tensor_hash(b)).encode())
        history.append(h.hexdigest())
        if not replay:save(snapshot,earlier.prior.export_state(acc,i+1,d,history),binary=True)
        print("replay" if replay else "fit",i+1,row["artist"],flush=True)
    arms={}
    for a in fusion.ARMS:
        g,b=acc[a+"_gram"],acc[a+"_cross"];theta,penalty,kkt=solve(g,b)
        arms[a]=dict(coefficients=theta.cpu().tolist(),weights_sha256=tensor_hash(theta),ridge=penalty,kkt=kkt,
                     gram_sha256=tensor_hash(g),cross_sha256=tensor_hash(b))
    doc=dict(schema=SCHEMA,plan_sha256=d,training_device="cuda:0",gpu_uuid=p["gpu_uuid"],arms=arms,artist_history=history,
             analytic_fits=2,fit_artists=len(artists),fit_crops=sum(len(r["clips"]) for r in artists),coefficients_per_arm=6)
    ep=out/"endpoint.json"
    if replay:
        if doc!=read(ep):raise ArithmeticError("Second full CUDA fit differs")
        save(out/"recovery-verification.json",dict(plan_sha256=d,endpoint_sha256=sha(ep),fit_artists=len(artists),exact_cuda_replay=True))
    elif ep.exists():
        if doc!=read(ep):raise ArithmeticError("Existing backing-transfer endpoint differs")
    else:save(ep,doc)


@torch.inference_mode()
def score(p,d,out,renderer):
    ep=out/"endpoint.json";state=read(ep);digest=sha(ep)
    if state["plan_sha256"]!=d or read(out/"recovery-verification.json")["endpoint_sha256"]!=digest:raise ValueError("Unknown fitted backing-transfer endpoint")
    weights={a:torch.tensor(state["arms"][a]["coefficients"],device="cuda",dtype=torch.float64) for a in fusion.ARMS}
    for domain,items in read(p["backing_addresses"]["path"])["held"].items():
        folder=out/domain;folder.mkdir(exist_ok=True)
        for i,item in enumerate(items):
            f=folder/f"{i:03}.json";identity=dict(item=item,plan_sha256=d,endpoint_sha256=digest,score_device="cuda:0")
            if f.is_file():
                if any(read(f)[k]!=v for k,v in identity.items()):raise ValueError("Changed held-artist identity")
                continue
            cuts=[]
            for offset in item["offsets"]:
                views={}
                for kind,m,t,base in renderer.cases(item|{"offset":offset}):
                    truth=t[...,START:STOP].double();mix=m[...,START:STOP]
                    values={"released":base[...,START:STOP]}
                    analysis=fusion.Passages(base);donors={}
                    for a in fusion.ARMS:
                        change,donors[a]=analysis.corrections(a,weights[a]);values[a]=estimate(m,base,change)
                    if any(not torch.isfinite(y).all() or not torch.equal(y[3],mix-((y[0]+y[1])+y[2])) or not torch.equal(y[:2],values["released"][:2]) for y in values.values()):
                        raise ArithmeticError("Backing transfer changed a rhythm stem or violated the residual")
                    views[kind]=dict(frames=STOP-START,mix_energy=mix.double().square().sum().item(),target_energy=truth.square().sum((1,2)).tolist(),
                        errors={a:(y.double()-truth).square().sum((1,2)).tolist() for a,y in values.items()},hashes={a:tensor_hash(y) for a,y in values.items()},exact_residual=True,exact_drums_bass=True,donors=donors)
                cuts.append(dict(offset=offset,views=views))
            save(f,identity|dict(cuts=cuts));print(domain,i+1,item["artist"],flush=True)


def requirements(tables):
    base=tables["matched_vs_released"];control=tables["matched_vs_energy"]
    enough=all(v["mean"] is not None and sum(v["artists"].values())>=20 for table in (base,control) for v in table.values())
    return dict(coverage=enough,four=enough and base["four_stems"]["mean"]>=.010 and base["four_stems"]["ci95"][0]>0,
        voice_other=enough and min(base[k]["mean"] for k in ("vocals","other"))>=.010,
        rhythm=enough and all(base[k]["mean"]==0 for k in ("drums","bass","drums_solo","drums_absent","bass_solo","bass_absent")),
        vocal_guards=enough and min(base[k]["mean"] for k in ("vocals_absent","vocals_solo"))>=-.050,
        same_cost=enough and control["four_stems"]["mean"]>=.003 and control["four_stems"]["ci95"][0]>0 and min(control[k]["mean"] for k in ("vocals","other"))>=0)


def report(p,d,out):
    held=read(p["backing_addresses"]["path"])["held"];panels={};crit={};files={}
    for domain,items in held.items():
        docs=[]
        for i,item in enumerate(items):
            path=out/domain/f"{i:03}.json";r=read(path)
            if r["item"]!=item or r["plan_sha256"]!=d or r["endpoint_sha256"]!=sha(out/"endpoint.json") or [cut["offset"] for cut in r["cuts"]]!=item["offsets"]:
                raise ValueError("Incomplete directional comparison")
            docs.append(r);files[domain+"/"+path.name]=sha(path)
        t={}
        for a,b in PAIRS:
            groups=defaultdict(list)
            for row in docs:groups[row["item"]["root"]].append(earlier.artist(row["cuts"],a,b))
            keys=next(iter(groups.values()))[0]
            t[a+"_vs_"+b]={k:interval({g:[v[k] for v in vs if v[k] is not None] for g,vs in groups.items()},SEED,domain=="studio") for k in keys}
        panels[domain]=t;crit[domain]=requirements(t)
    winner="matched" if all(all(v.values()) for v in crit.values()) else None
    save(out/"result.json",dict(plan_sha256=d,endpoint_sha256=sha(out/"endpoint.json"),panels=panels,criteria=crit,files=files,
         selected=winner,qualifies=winner is not None,training_device="cuda:0",analytic_fits=2,optimizer_updates=0))


def main():
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("mode",choices=("fit","replay","score","report"))
    cli.add_argument("--plan",type=Path,required=True);cli.add_argument("--sha256",required=True);cli.add_argument("--output",type=Path,required=True)
    a=cli.parse_args();p=read(a.plan);r=p["objective"]
    if (sha(a.plan)!=a.sha256 or p["schema"]!=SCHEMA or p["fit_device"]!="cuda" or
        (r["seed"],r["crop_samples"],r["score_start"],r["score_stop"],r["n_fft"],r["hop"],r["grid_hops"],r["coefficient_bounds"],r["ridge_fraction"],r["relative_error_floor"],r["view_weights"])!=
        (SEED,SIZE,START,STOP,fusion.NFFT,fusion.HOP,fusion.GRID,[0.,1.],.001,.001,[.70]+[.05]*6) or
        any(sha(f)!=h for f,h in (p["source_bindings"]|p["input_bindings"]).items())):raise ValueError("Changed directional comparison")
    allowed(p)
    if a.mode=="report":report(p,a.sha256,a.output);return
    if os.environ["CUDA_VISIBLE_DEVICES"]!=p["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError("Registered GPU unavailable")
    configure(SEED,"cuda")
    if runtime("cuda")!=p["training_runtime"]:raise RuntimeError("Incompatible CUDA runtime")
    renderer=Renderer(p)
    if a.mode=="score":score(p,a.sha256,a.output,renderer)
    else:fit(p,a.sha256,a.output,renderer,replay=a.mode=="replay")


if __name__=="__main__":main()
