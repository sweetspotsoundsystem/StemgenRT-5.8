"""Fit matched four-pass offline separators to physical sources on the registered CUDA device."""
import argparse
from collections import defaultdict
import hashlib
import os
from pathlib import Path

import numpy as np
import torch

from . import activity_gated_exchange_training as earlier
from . import ni_stem_audio, reverse_context_fusion as fusion
from .joint_residual_training import check_track, read_audio
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed, read, save, sha
from .solo_routing_catalogues import interval

SCHEMA="reverse-context-offline-fusion-v1"
SEED=20261477
SIZE,START,STOP=296960,120832,176128
ROLES,KINDS=earlier.ROLES,earlier.KINDS
PAIRS=(("reverse","released"),("forward","released"),("reverse","forward"))
tensor_hash=earlier.prior.tensor_hash


class Renderer(earlier.Renderer):
    def material(self,item):
        if item["root"]=="commercial_training" or "path" in item:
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
            released,additional=fusion.passes(wave.numpy(),self.render)
            yield kind,wave.to("cuda"),physical.to("cuda"),torch.from_numpy(released).to("cuda"),{k:torch.from_numpy(v).to("cuda") for k,v in additional.items()}


def bands(released,fourth,start,stop):
    left=max(0,start-fusion.HALF);right=min(released.shape[-1],stop+fusion.HALF)
    delta=fourth[:3,:,left:right].double()-released[:3,:,left:right].double()
    n=right-left;size=1 << (n+fusion.TAPS-2).bit_length()
    taps=torch.from_numpy(fusion.kernels()).to(delta.device)
    h=torch.fft.rfft(taps,n=size);spec=torch.fft.rfft(delta,n=size)
    at=fusion.HALF+start-left;end=at+(stop-start)
    low,midlow=[torch.fft.irfft(spec*transfer,n=size)[...,at:end] for transfer in h]
    return torch.stack((low,midlow-low,delta[...,start-left:stop-left]-midlow),-1)


def estimate(mix,base,components,theta,start=START,stop=STOP):
    primary=(base[:3,:,start:stop].double()+(components*theta.reshape(3,1,1,3)).sum(-1)).float()
    d,b,v=primary
    return torch.stack((d,b,v,mix[:,start:stop]-((d+b)+v)))


def equations(mix,truth,released,extra):
    if mix.device.type!="cuda":
        raise RuntimeError("Fourth-pass coefficient fitting requires CUDA")
    sl=slice(START,STOP)
    target=truth[...,sl].double()-released[...,sl].double()
    power=mix[:,sl].double().square().sum()
    den=torch.maximum(target.square().sum((1,2)),.001*power).clamp_min(2e-12*(STOP-START))
    result={}
    for name in fusion.ARMS:
        features=bands(released,extra[name],START,STOP)
        z=features.reshape(3,-1,3)
        other=-z.permute(1,0,2).reshape(-1,9)
        g=other.T@other/den[3];b=other.T@target[3].flatten()/den[3]
        for k in range(3):
            j=slice(3*k,3*k+3)
            g[j,j].add_(z[k].T@z[k]/den[k])
            b[j].add_(z[k].T@target[k].flatten()/den[k])
        result[name]=(g*.25,b*.25)
    return result


def solve(g,b):
    """Enumerate bound statuses in CUDA batches and verify constrained stationarity."""
    if g.device.type!="cuda" or b.device!=g.device or g.shape!=(9,9) or b.shape!=(9,):
        raise RuntimeError("The bounded ridge solve requires nine-dimensional CUDA statistics")
    eye=torch.eye(9,device=g.device,dtype=torch.float64)
    penalty=.0005*g.diagonal().mean().clamp_min(1e-12)
    left=g+penalty*eye
    digits=torch.tensor([3**k for k in range(9)],device=g.device)
    scale=left.abs().max().clamp_min(1e-12)
    best=None;best_value=None
    for start in range(0,3**9,1024):
        status=(torch.arange(start,min(start+1024,3**9),device=g.device)[:,None]//digits)%3
        free=status==1
        rows=torch.where(free[:,:,None],left[None],eye[None])
        rhs=torch.where(free,b[None],(status==2).double()*.5)
        theta,info=torch.linalg.solve_ex(rows,rhs.unsqueeze(-1),check_errors=False)
        theta=theta.squeeze(-1)
        gradient=theta@left.T-b
        err=(theta-(theta-gradient/scale).clamp(0.,.5)).abs().amax(1)
        good=(info==0)&torch.isfinite(theta).all(1)&(err<=2e-10)
        if bool(good.any()):
            values=.5*(theta*(theta@left.T)).sum(1)-(theta*b).sum(1)
            sel=torch.where(good,values,torch.inf).argmin()
            candidate=values[sel].item()
            if best_value is None or candidate<best_value:
                best_value=candidate;best=theta[sel].clamp(0.,.5).clone()
    if best is None:
        raise ArithmeticError("No bounded CUDA solution satisfies the KKT conditions")
    kkt=(best-(best-(left@best-b)/scale).clamp(0.,.5)).abs().max().item()
    if kkt>1e-8:
        raise ArithmeticError("Inaccurate bounded ridge fit")
    return best.reshape(3,3),penalty.item(),kkt


@torch.inference_mode()
def fit(p,d,out,renderer,*,replay):
    artists=read(p["fusion_addresses"]["path"])["fit"]
    acc={a+suffix:torch.zeros(shape,device="cuda",dtype=torch.float64) for a in fusion.ARMS for suffix,shape in (("_gram",(9,9)),("_cross",(9,)))}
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
            for kind,m,t,release,extra in renderer.cases(item):
                w=(.70 if kind=="natural" else .05)/(2*count*len(row["clips"]))
                for a,(g,b) in equations(m,t,release,extra).items():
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
             analytic_fits=2,fit_artists=len(artists),fit_crops=sum(len(r["clips"]) for r in artists),coefficients_per_arm=9)
    ep=out/"endpoint.json"
    if replay:
        if doc!=read(ep):raise ArithmeticError("Second full CUDA fit differs")
        save(out/"recovery-verification.json",dict(plan_sha256=d,endpoint_sha256=sha(ep),fit_artists=len(artists),exact_cuda_replay=True))
    elif ep.exists():
        if doc!=read(ep):raise ArithmeticError("Existing fourth-pass endpoint differs")
    else:save(ep,doc)


@torch.inference_mode()
def score(p,d,out,renderer):
    ep=out/"endpoint.json";state=read(ep);digest=sha(ep)
    if state["plan_sha256"]!=d or read(out/"recovery-verification.json")["endpoint_sha256"]!=digest:raise ValueError("Unknown fitted fourth-pass endpoint")
    weights={a:torch.tensor(state["arms"][a]["coefficients"],device="cuda",dtype=torch.float64) for a in fusion.ARMS}
    for domain,items in read(p["fusion_addresses"]["path"])["held"].items():
        folder=out/domain;folder.mkdir(exist_ok=True)
        for i,item in enumerate(items):
            f=folder/f"{i:03}.json";identity=dict(item=item,plan_sha256=d,endpoint_sha256=digest,score_device="cuda:0")
            if f.is_file():
                if any(read(f)[k]!=v for k,v in identity.items()):raise ValueError("Changed held-artist identity")
                continue
            cuts=[]
            for offset in item["offsets"]:
                views={}
                for kind,m,t,base,extra in renderer.cases(item|{"offset":offset}):
                    truth=t[...,START:STOP].double();mix=m[...,START:STOP]
                    values={"released":base[...,START:STOP]}
                    for a in fusion.ARMS:values[a]=estimate(m,base,bands(base,extra[a],START,STOP),weights[a])
                    if any(not torch.isfinite(y).all() or not torch.equal(y[3],mix-((y[0]+y[1])+y[2])) for y in values.values()):
                        raise ArithmeticError("A fourth-pass waveform failed physical reconstruction")
                    views[kind]=dict(frames=STOP-START,mix_energy=mix.double().square().sum().item(),target_energy=truth.square().sum((1,2)).tolist(),
                        errors={a:(y.double()-truth).square().sum((1,2)).tolist() for a,y in values.items()},hashes={a:tensor_hash(y) for a,y in values.items()},exact_residual=True)
                cuts.append(dict(offset=offset,views=views))
            save(f,identity|dict(cuts=cuts));print(domain,i+1,item["artist"],flush=True)


def requirements(tables,arm):
    base=tables[arm+"_vs_released"];contrast=tables["reverse_vs_forward"]["four_stems"];primary=arm=="reverse"
    enough=all(v["mean"] is not None and sum(v["artists"].values())>=20 for v in [*base.values(),contrast])
    four=base["four_stems"];ci="ci95" if primary else "ci975"
    q=dict(coverage=enough,four=enough and four["mean"]>=(.015 if primary else .010) and four[ci][0]>0,
           vocals_other=enough and all(base[k]["mean"]>=0 for k in ("vocals","other")),
           rhythm=enough and all(base[k]["mean"]>=-.007 for k in ("drums","bass")),
           guards=enough and all(base[k]["mean"]>=-.050 for k in KINDS[1:]))
    if primary:q["equal_cost"]=enough and contrast["mean"]>=.005 and contrast["ci95"][0]>0
    return q


def report(p,d,out):
    held=read(p["fusion_addresses"]["path"])["held"];panels={};crit={};files={}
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
        panels[domain]=t;crit[domain]={a:requirements(t,a) for a in fusion.ARMS}
    winner=next((a for a in ("reverse","forward") if all(all(v[a].values()) for v in crit.values())),None)
    save(out/"result.json",dict(plan_sha256=d,endpoint_sha256=sha(out/"endpoint.json"),panels=panels,criteria=crit,files=files,
         selected=winner,qualifies=winner is not None,training_device="cuda:0",analytic_fits=2,optimizer_updates=0))


def main():
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("mode",choices=("fit","replay","score","report"))
    cli.add_argument("--plan",type=Path,required=True);cli.add_argument("--sha256",required=True);cli.add_argument("--output",type=Path,required=True)
    a=cli.parse_args();p=read(a.plan);r=p["objective"]
    if (sha(a.plan)!=a.sha256 or p["schema"]!=SCHEMA or p["fit_device"]!="cuda" or
        (r["seed"],r["crop_samples"],r["score_start"],r["score_stop"],r["band_edges_hz"],r["fir_taps"],r["coefficient_bounds"],r["ridge_fraction"],r["relative_error_floor"],r["view_weights"])!=
        (SEED,SIZE,START,STOP,list(fusion.EDGES),fusion.TAPS,[0.,.5],.0005,.001,[.70]+[.05]*6) or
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
