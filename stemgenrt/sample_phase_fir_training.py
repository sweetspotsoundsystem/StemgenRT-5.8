"""Fit matched stationary and hop-periodic output corrections on CUDA."""
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import os

import numpy as np
import torch

from . import checkpoint, fader_null, ni_stem_audio, parallel_residual_vocals as native
from . import rate_shift_ensemble as teacher, rate_shift_screen as pilot, sample_phase_fir as fir
from . import vocal_consensus_oracle as source
from .joint_teacher_training import configure,runtime
from .joint_residual_training import check_track,read_audio
from .peer_readout_training import allowed,read,save,sha
from .vocal_symmetry_training import systems

SCHEMA="sample-phase-fir-distillation-v1"
SEED=20261443
SIZE,START,STOP=153600,120832,152576
ROLES=fader_null.SOURCES
KINDS=("natural","vocal_solo","vocal_absent")
PAIRS=(("periodic","original"),("stationary","original"),("periodic","stationary"),("offset","original"))


def tensor_hash(x):
    return checkpoint.state_sha256({"value":x})


def design(x,start,stop,arm):
    taps=fir.TAPS[arm]
    rows=torch.stack([x[...,start-l:stop-l].permute(1,2,0) for l in taps],dim=2).double()
    table=torch.from_numpy(fir.basis(arm)).to(x.device)
    phase=table[torch.arange(start,stop,device=x.device)%fir.HOP]
    return (rows[...,None]*phase[None,:,None,None,:]).reshape(-1,140)


def target_delta(base,offline,reference):
    """Project the teacher and physical target errors onto exact four-stem closure."""
    delta=.75*(offline.double()-base.double())+.25*(reference.double()-base.double())
    return (delta[:3]-.25*delta.sum(dim=0)).permute(1,2,0).reshape(-1,3)


def equations(x,base,offline,reference):
    if x.device.type!="cuda":
        raise RuntimeError("FIR sufficient statistics require the registered GPU")
    mass=x[0,:,START:STOP].double().square().sum().clamp_min(2e-12*(STOP-START))
    gs={k:torch.zeros((140,140),device=x.device,dtype=torch.float64) for k in fir.ARMS}
    bs={k:torch.zeros((140,3),device=x.device,dtype=torch.float64) for k in fir.ARMS}
    for at in range(START,STOP,4096):
        end=min(STOP,at+4096);sl=slice(at,end)
        target=target_delta(base[...,sl],offline[...,sl],reference[...,sl])
        for arm in fir.ARMS:
            z=design(x,at,end,arm)
            gs[arm].add_(z.T@z);bs[arm].add_(z.T@target)
    return {a:(gs[a]/mass,bs[a]/mass) for a in fir.ARMS}


def solve(g,b,ridge=.002):
    if g.device.type!="cuda" or b.device!=g.device or g.shape!=(140,140) or b.shape!=(140,3):
        raise RuntimeError("Both FIR fits require full double-precision CUDA statistics")
    scale=ridge*g.diagonal().mean().clamp_min(1e-12)
    a=g+scale*torch.eye(140,device=g.device,dtype=g.dtype)
    theta=torch.linalg.solve(a,b)
    error=((a@theta-b).abs().max()/b.abs().max().clamp_min(1e-12)).item()
    if not torch.isfinite(theta).all() or error>1e-9:
        raise ArithmeticError("Inaccurate or nonfinite registered ridge solve")
    return theta,float(scale.item()),error


class Renderer:
    def __init__(self,p):
        self.plan=p
        children=systems(p,"cuda");self.tracks=children[0]
        self.peers=fader_null.peer_models(children)
        donors,self.knots=source.sources(p,self.peers,"cuda");self.schedule,self.expert=donors["joint"]
        self.commercial={x["id"]:x for x in read(p["commercial_training"]["path"])["songs"]}
        self.seen=set();self.cached_id=None;self.cached=None

    def material(self,item):
        if item["root"]=="commercial_training" or "path" in item:
            row=item if "path" in item else self.commercial[item["id"]]
            if self.cached_id!=row["id"]:
                self.cached=None
                self.cached,_=ni_stem_audio.decode(row["path"],row["source_sha256"],expected_frames=row["stream_frames"])
                self.cached_id=row["id"]
            at=item["offset"]
            media={k:v[:,at:at+SIZE].contiguous() for k,v in self.cached.items()}
        else:
            track=self.tracks[item["id"]];check_track(track,item)
            media=read_audio(track,item["offset"],self.plan|{"warmup_samples":0,"scored_samples":SIZE},self.seen)
        if any(v.shape!=(2,SIZE) for v in media.values()):
            raise ValueError("Incomplete registered stereo excerpt")
        return media

    def render(self,w):
        v=native.render(self.peers,torch.from_numpy(w)[None],"cuda",self.plan["teacher_gain"],self.expert,self.knots,self.schedule,
                        refine_roundoff=True,block=32768)
        return v[0].numpy()

    def views(self,item):
        media=self.material(item);truth=torch.stack([media[k] for k in ROLES])
        isolated=torch.zeros_like(truth);isolated[2]=truth[2]
        for name,w,refs in zip(KINDS,(media["mixture"],truth[2],media["mixture"]-truth[2]),(truth,isolated,truth-isolated),strict=True):
            allowed(self.plan)
            views=teacher.offline_views(w.numpy(),self.render,("offset",))
            base,offline=[torch.from_numpy(views[key]).to("cuda") for key in ("original","offset")]
            yield name,torch.cat((w[None].to("cuda"),base[:3])),base,offline,refs.to("cuda")


def aggregate_keys():
    return {arm+"_"+role:torch.zeros((140,width),device="cuda",dtype=torch.float64)
            for arm in fir.ARMS for role,width in (("gram",140),("cross",3))}


def export_state(aggregate,index,digest,history):
    return {k:v.cpu().numpy() for k,v in aggregate.items()}|dict(index=np.int64(index),digest=np.array(digest),history=np.asarray(history,dtype="U64"))


@torch.inference_mode()
def fit(p,digest,out,renderer,*,replay=False):
    rows=read(p["fir_addresses"]["path"])["fit"];history=[];index=0
    aggregate=aggregate_keys();snapshot=out/"fit-state.npz"
    if snapshot.is_file() and not replay:
        with np.load(snapshot,allow_pickle=False) as state:
            if state["digest"].item()!=digest:
                raise ValueError("Checkpoint belongs to another FIR fit")
            index=int(state["index"]);history=state["history"].tolist()
            if index!=len(history) or not 0<=index<=len(rows):
                raise ValueError("Invalid completed artist count")
            for k in aggregate:aggregate[k].copy_(torch.from_numpy(state[k]).to("cuda"))
    for i,artist in enumerate(rows):
        if i<index:continue
        group="commercial" if artist["root"]=="commercial_training" else "studio"
        same=sum((r["root"]=="commercial_training")==(group=="commercial") for r in rows)
        identity=hashlib.sha256()
        for item in artist["clips"]:
            for j,(kind,x,base,offline,refs) in enumerate(renderer.views(item)):
                q=equations(x,base,offline,refs)
                w=(.70,.15,.15)[j]/(2*same*len(artist["clips"]))
                for a,(g,b) in q.items():
                    aggregate[a+"_gram"].add_(g,alpha=w);aggregate[a+"_cross"].add_(b,alpha=w)
                    identity.update((tensor_hash(g)+tensor_hash(b)).encode())
        history.append(identity.hexdigest())
        if not replay:
            save(snapshot,export_state(aggregate,i+1,digest,history),binary=True)
        print("replay" if replay else "fit",i+1,artist["artist"],flush=True)
    result={}
    for a in fir.ARMS:
        g,b=aggregate[a+"_gram"],aggregate[a+"_cross"]
        weights,penalty,error=solve(g,b)
        result[a]=dict(coefficients=weights.cpu().tolist(),weights_sha256=tensor_hash(weights),gram_sha256=tensor_hash(g),
                       cross_sha256=tensor_hash(b),ridge=penalty,normal_equation_error=error)
    final=dict(schema=SCHEMA,plan_sha256=digest,arms=result,training_device="cuda:0",gpu_uuid=p["gpu_uuid"],
               artist_history=history,fit_artists=len(rows),fit_crops=sum(len(v["clips"]) for v in rows),coefficients_per_arm=420,analytic_fits=2)
    endpoint=out/"endpoint.json"
    if replay:
        if final!=read(endpoint):raise ArithmeticError("Full CUDA replay changed the sufficient statistics or fitted weights")
        save(out/"recovery-verification.json",dict(plan_sha256=digest,endpoint_sha256=sha(endpoint),fit_artists=len(rows),exact_cuda_replay=True))
    elif endpoint.exists():
        if final!=read(endpoint):raise ValueError("Changed fitted FIR endpoint")
    else:save(endpoint,final)


def corrected(x,base,theta,arm,left=START,right=STOP):
    result=torch.empty((4,2,right-left),device=x.device,dtype=torch.float32)
    for at in range(left,right,4096):
        until=min(right,at+4096);sl=slice(at,until);dest=slice(at-left,until-left)
        y=design(x,at,until,arm)@theta
        result[:3,:,dest]=(base[:3,:,sl].double()+y.reshape(2,until-at,3).permute(2,0,1)).float()
    result[3]=x[0,:,left:right]-((result[0]+result[1])+result[2])
    return result


@torch.inference_mode()
def score(p,digest,out,renderer):
    endpoint=read(out/"endpoint.json");h=sha(out/"endpoint.json")
    if read(out/"recovery-verification.json")["endpoint_sha256"]!=h or endpoint["plan_sha256"]!=digest:
        raise ValueError("Unauthenticated fitted correction")
    weights={a:torch.tensor(endpoint["arms"][a]["coefficients"],device="cuda",dtype=torch.float64) for a in fir.ARMS}
    for domain,items in read(p["fir_addresses"]["path"])["held"].items():
        folder=out/domain;folder.mkdir(exist_ok=True)
        for i,item in enumerate(items):
            allowed(p);f=folder/f"{i:03}.json"
            identity=dict(item=item,plan_sha256=digest,endpoint_sha256=h,score_device="cuda:0")
            if f.is_file():
                prev=read(f)
                if any(prev[k]!=v for k,v in identity.items()):raise ValueError("Changed held artist")
                continue
            cuts=[]
            for at in item["offsets"]:
                views={}
                for kind,x,base,offline,truth in renderer.views(item|{"offset":at}):
                    sl=slice(START,STOP);reference=truth[...,sl].double();mix=x[0,:,sl]
                    ys={"original":base[...,sl],"offset":offline[...,sl]}
                    ys.update({a:corrected(x,base,w,a) for a,w in weights.items()})
                    for y in ys.values():
                        if not torch.equal(y[3],mix-((y[0]+y[1])+y[2])) or not torch.isfinite(y).all():
                            raise ArithmeticError("Nonfinite or non-additive held separation")
                    views[kind]=dict(frames=STOP-START,mix_energy=mix.double().square().sum().item(),
                        target_energy=reference.square().sum((-1,-2)).tolist(),errors={a:(y.double()-reference).square().sum((-1,-2)).tolist() for a,y in ys.items()},
                        hashes={a:tensor_hash(y) for a,y in ys.items()},exact_residual=True)
                cuts.append(dict(offset=at,views=views))
            save(f,identity|dict(cuts=cuts));print(domain,i+1,item["artist"],flush=True)


def report(p,digest,out):
    from .solo_routing_catalogues import interval
    held=read(p["fir_addresses"]["path"])["held"];panels={};criteria={};files={}
    for domain,items in held.items():
        docs=[]
        for i,item in enumerate(items):
            f=out/domain/f"{i:03}.json";doc=read(f)
            if doc["item"]!=item or doc["plan_sha256"]!=digest or doc["endpoint_sha256"]!=sha(out/"endpoint.json") or [r["offset"] for r in doc["cuts"]]!=item["offsets"]:
                raise ValueError("Incomplete held-artist records")
            docs.append(doc);files[domain+"/"+f.name]=sha(f)
        tables={}
        for a,b in PAIRS:
            groups=defaultdict(list)
            for row in docs:groups[row["item"]["root"]].append(pilot.artist_scores(row["cuts"],a,b))
            tables[a+"_vs_"+b]={k:interval({g:[r[k] for r in bucket if r[k] is not None] for g,bucket in groups.items()},SEED,domain=="studio") for k in pilot.METRICS}
        direct=tables["periodic_vs_original"];matched=tables["periodic_vs_stationary"]["four_stems"];four=direct["four_stems"]
        enough=min(sum(v["artists"].values()) for v in [*direct.values(),matched])>=20
        criteria[domain]=dict(coverage=enough,four=enough and four["mean"]>=.010 and four["ci95"][0]>0,
            vocals_other=enough and all(direct[k]["mean"]>0 for k in ("vocals","other")),
            rhythm=enough and min(direct[k]["mean"] for k in ("drums","bass"))>=-.005,
            guards=enough and min(direct[k]["mean"] for k in KINDS[1:])>=-.050,
            control=enough and matched["mean"]>=.003 and matched["ci95"][0]>0)
        panels[domain]=tables
    save(out/"result.json",dict(plan_sha256=digest,endpoint_sha256=sha(out/"endpoint.json"),panels=panels,criteria=criteria,files=files,
                               qualifies=all(all(v.values()) for v in criteria.values()),fit_device="cuda:0",analytic_fits=2,optimizer_updates=0))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("fit","replay","score","report"))
    cli.add_argument("--plan",type=Path,required=True);cli.add_argument("--sha256",required=True);cli.add_argument("--output",type=Path,required=True)
    arg=cli.parse_args();p=read(arg.plan);d=arg.sha256;out=arg.output
    rule=p["objective"]
    if (sha(arg.plan)!=d or p["schema"]!=SCHEMA or rule["seed"]!=SEED or p["fit_device"]!="cuda" or
            (rule["phase_taps"],rule["control_taps"],rule["harmonics"],rule["teacher_weight"],rule["physical_weight"],rule["ridge_fraction"])!=
            (list(fir.TAPS["periodic"]),list(fir.TAPS["stationary"]),[1,2,3],.75,.25,.002)
            or (rule["crop_samples"],rule["score_start"],rule["score_stop"],rule["view_weights"])!=(SIZE,START,STOP,[.70,.15,.15])
            or any(sha(k)!=v for k,v in (p["source_bindings"]|p["input_bindings"]).items())):
        raise ValueError("Changed the registered FIR study")
    allowed(p)
    if arg.mode=="report":
        report(p,d,out);return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("Registered GPU is unavailable for the FIR fit or score")
    configure(SEED,"cuda")
    if runtime("cuda")!=p["training_runtime"]:raise RuntimeError("Registered CUDA environment changed")
    renderer=Renderer(p)
    if arg.mode=="score":score(p,d,out,renderer)
    else:fit(p,d,out,renderer,replay=arg.mode=="replay")


if __name__=="__main__":main()
