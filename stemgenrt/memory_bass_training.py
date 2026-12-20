"""Fit paired nonlinear Bass heads from same-hop source memories and physical waveform labels."""
import argparse
import copy
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import checkpoint,data,drum_conditioned_bass as cascade,drum_conditioned_report as comparison
from . import drum_conditioned_training as source,fader_null,memory_bass as model
from .joint_residual_training import check_track,read_audio
from .joint_teacher_training import configure,runtime
from .peer_readout_training import allowed,read,record_lock,save,sha
from .vocal_symmetry_training import systems


@torch.inference_mode()
def artist_stats(p,digest,net,track,item,index,static,weight,device):
    groups=[[] for _ in range(3)];sampled={};seen=set()
    for j,passage in enumerate(item["passages"]):
        allowed(p);at=passage["offset"];media=read_audio(track,at,p,seen)
        mix,truth=source.views(media,j in (0,len(item["passages"])-1))
        bass,bmem=model.with_memory(net["bass"],mix,device);drums,dmem=model.with_memory(net["drums"],mix,device)
        vocals=cascade.stream(net["vocals"],mix,device);alternative=cascade.stream(net["bass"],mix-drums,device)
        target=bass+weight*cascade.activity(mix,bass,device)[:,None]*(alternative-bass)
        rng=np.random.default_rng(np.random.SeedSequence([p["seed"],index,j]))
        picks=(np.sort(rng.choice(p["scored_samples"]//128,48,replace=False))+p["warmup_samples"]//128).tolist()
        sampled[str(at)]=picks
        for left,n,base,fields,ctx in model.chunks(mix,bass,drums,bmem,dmem,static,device):
            start=left//128
            indices=[i-start for i in picks if start<=i<start+n//128]
            if not indices:continue
            ix=torch.tensor(indices,device=device);sl=slice(left,left+n)
            # One observed response per actual stereo sample, with a fixed set of complete hops.
            design=fields.index_select(3,ix).permute(0,3,1,4,2).flatten(2,3).double()
            m,dr,vo,tb,to,trained=[w[...,sl].to(device) for w in (mix,drums,vocals,truth["bass"],truth["other"],target)]
            rem=m-((dr+base)+vo)
            select=lambda x:x.double().unflatten(-1,(-1,128)).index_select(2,ix).transpose(1,2).flatten(2)
            y=torch.stack((select(tb)-select(base),select(rem)-select(to),select(trained)-select(base)),3)
            norm=torch.stack((y[...,0].square().sum(-1),y[...,1].square().sum(-1),select(m).square().sum(-1)),2)
            gram=design.transpose(-1,-2)@design;rhs=design.transpose(-1,-2)@y;context=ctx.index_select(1,ix)
            for k in range(len(mix)):groups[k].append((gram[k],rhs[k],norm[k],context[k]))
    size=12*48;out={k:[] for k in ("gram","rhs","context")};counts=[]
    for rows,count,rate in zip(groups,(8*48,2*48,2*48),(.8,.1,.1),strict=True):
        q,h,normal,c=[torch.cat(v,dim=0) for v in zip(*rows,strict=True)]
        if len(q)!=count:raise ValueError("Incomplete artist training hops")
        eb,eo,mass=normal.sum(0);floor=(mass*1e-4).clamp_min(1e-12)
        wb=.8/eb.maximum(floor);wo=.2/eo.maximum(floor)
        ordinary=wb*h[...,0]+wo*h[...,1]
        targets=torch.stack((ordinary,.5*ordinary+.5*(wb+wo)*h[...,2]),-1)
        out["gram"].append((q*(size*rate*(wb+wo))).float());out["rhs"].append((targets*(size*rate)).float());out["context"].append(c)
        counts.append(count)
    values={k:torch.cat(v).contiguous().cpu() for k,v in out.items()}
    if not all(t.isfinite().all() for t in values.values()):raise ArithmeticError("Invalid waveform statistics")
    return dict(plan_sha256=digest,item=item,device=str(device),samples=sampled,counts=counts,values=values,state_sha256=checkpoint.state_sha256(values))


def corpus(p,digest,children,out,replay,device):
    net=fader_null.peer_models(children);static=model.load_static(p,device);t=p["teacher"]
    w=float(cascade.calibrated(read(t["plan_path"]),t["checkpoint_path"],t["checkpoint_sha256"],device,plan_sha256=t["plan_sha256"])["second_pass"])
    folder=out/"artists";folder.mkdir(exist_ok=True);files={};all_values={k:[] for k in ("gram","rhs","context")}
    for i,item in enumerate(p["fit"]):
        allowed(p);f=folder/f"{i:03}.pt";track=children[0][item["id"]];check_track(track,item)
        if not f.is_file():
            if replay:raise ValueError("Missing saved fit observations")
            checkpoint._atomic_save(f,artist_stats(p,digest,net,track,item,i,static,w,device))
        row=torch.load(f,map_location="cpu",weights_only=True)
        if row["device"]!=str(device) or row["item"]!=item or row["plan_sha256"]!=digest or row["state_sha256"]!=checkpoint.state_sha256(row["values"]):
            raise ValueError("Wrong per-artist training cache")
        files[f.name]=sha(f)
        for k,values in all_values.items():values.append(row["values"][k])
        print("artist",i+1,item["artist"],flush=True)
    dimensions=(net["bass"].base.global_width,net["drums"].global_width)
    result={k:torch.cat(v).to(device) for k,v in all_values.items()}
    if result["context"].shape!=(24*12*48,sum(dimensions)+4):raise ValueError("Unexpected memory dimensions")
    return result,files,dimensions


def optimizer_hash(state):
    values={f"{arm}/{i}/{key}":v for arm,doc in state.items() for i,entries in doc["state"].items() for key,v in entries.items()}
    return checkpoint.state_sha256(values)


def fit(p,digest,out,children,replay):
    device=next(children[3].parameters()).device
    if device.type!="cuda":raise RuntimeError("Memory head fitting requires CUDA")
    data_,files,dims=corpus(p,digest,children,out,replay,device)
    with torch.device(device):
        one=model.MemoryBassHead(dims)
        heads=nn.ModuleDict({"supervised":one,"distilled":copy.deepcopy(one)})
    options={arm:torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.001,foreach=False,capturable=True) for arm,head in heads.items()}
    identity=dict(schema=p["schema"],plan_sha256=digest,parents=p["peers"],static_student=p["static_student"],teacher=p["teacher"],device=str(device),
                  dimensions=list(dims),files=files,training_runtime=p["training_runtime"])
    def snapshot(step):
        params=checkpoint._cpu_tree(heads.state_dict());opt=checkpoint._cpu_tree({k:v.state_dict() for k,v in options.items()})
        return identity|dict(step=step,parameters=params,state_sha256=checkpoint.state_sha256(params),optimizers=opt,optimizer_sha256=optimizer_hash(opt))
    latest=out/"optim.pt";anchor=out/"replay-anchor.pt";final=out/"student.pt";source_file=anchor if replay else latest
    step=0
    if source_file.exists():
        row=torch.load(source_file,map_location="cpu",weights_only=True)
        if any(row[k]!=v for k,v in identity.items()) or row["state_sha256"]!=checkpoint.state_sha256(row["parameters"]) or optimizer_hash(row["optimizers"])!=row["optimizer_sha256"]:
            raise ValueError("Training state or fitting observations changed")
        heads.load_state_dict(row["parameters"],strict=True)
        for arm,opt in options.items():opt.load_state_dict(row["optimizers"][arm])
        step=row["step"]
    if replay and step!=736:raise RuntimeError("Recovery must replay the final 32 steps")
    for step in range(step+1,769):
        allowed(p)
        rng=torch.Generator(device=device).manual_seed(p["seed"]+step)
        selected=torch.randint(len(data_["context"]),(256,),generator=rng,device=device)
        gram=data_["gram"][selected];rhs=data_["rhs"][selected];ctx=data_["context"][selected]
        for j,(key,head) in enumerate(heads.items()):
            opt=options[key];opt.zero_grad(set_to_none=True);pred=head(ctx)
            quadratic=(pred*(gram@pred.unsqueeze(-1)).squeeze(-1)).sum(-1)
            loss=(quadratic-2*(pred*rhs[...,j]).sum(-1)).mean()
            if not loss.isfinite():raise ArithmeticError("Nonfinite memory objective")
            loss.backward()
            if any(v.grad is None or v.grad.device!=device for v in head.parameters()):raise ValueError("Memory head gradient left CUDA")
            nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True);opt.step()
        if not replay and (step%64==0 or step==736):
            snap=snapshot(step)
            if step==736:checkpoint._atomic_save(anchor,snap)
            checkpoint._atomic_save(latest,snap);print("CUDA updates",step,flush=True)
    finished=snapshot(768)
    if replay or final.is_file():
        prior=torch.load(final,map_location="cpu",weights_only=True)
        if any(prior[k]!=finished[k] for k in ("state_sha256","optimizer_sha256","step","files","plan_sha256")):raise ArithmeticError("Replayed AdamW endpoint differs")
    else:checkpoint._atomic_save(final,finished)
    endpoint=dict(plan_sha256=digest,checkpoint_sha256=sha(final),state_sha256=finished["state_sha256"],optimizer_sha256=finished["optimizer_sha256"],
                  anchor_sha256=sha(anchor),files=files,device=str(device),steps_per_arm=768,dimensions=list(dims))
    if replay:
        if read(out/"endpoint.json")!=endpoint:raise ValueError("Replayed endpoint metadata differs")
        save(out/"recovery-verification.json",dict(plan_sha256=digest,endpoint_sha256=sha(out/"endpoint.json"),identical_parameters=True,identical_optimizer=True,replayed_updates_per_arm=32,device=str(device)))
    else:save(out/"endpoint.json",endpoint)
    print("Paired endpoints",finished["state_sha256"],flush=True)


@torch.inference_mode()
def measure(net,mix,truth,start,static,heads,device):
    b,bm=model.with_memory(net["bass"],mix,device);d,dm=model.with_memory(net["drums"],mix,device);v=cascade.stream(net["vocals"],mix,device)
    batch=len(mix);signal=torch.zeros(batch,4,device=device,dtype=torch.float64);power=signal[:,0].clone()
    errors={k:torch.zeros_like(signal) for k in ("parent","static",*model.ARMS)};closure={k:0. for k in errors}
    for left,n,base,fields,ctx in model.chunks(mix,b,d,bm,dm,static,device):
        cut=max(0,start-left)
        if cut>=n:continue
        sl=slice(left+cut,left+n);local=slice(cut,n)
        m,bs,dr,vo=[w[...,sl].to(device) for w in (mix,b,d,v)]
        ref=torch.stack([truth[s][...,sl].to(device) for s in fader_null.SOURCES],1).double()
        signal+=ref.square().sum((2,3));power+=m.double().square().sum((1,2))
        values={"parent":bs,"static":base[...,local]}
        for arm,h in heads.items():values[arm]=(base+model.dynamic(h(ctx),fields))[...,local]
        for key,chosen in values.items():
            pred=torch.stack((dr,chosen,vo,m-((dr+chosen)+vo)),1).double()
            errors[key]+=(pred-ref).square().sum((2,3));closure[key]=max(closure[key],float((pred.sum(1)-m).abs().max()))
    if max(closure.values())>2e-6:raise ArithmeticError("Estimated stems lost physical mixture closure")
    return [dict(frames=mix.shape[-1]-start,signal=signal[i].tolist(),mix_energy=float(power[i]),errors={k:v[i].tolist() for k,v in errors.items()},closure=closure) for i in range(batch)]


def assess(p,digest,out,children,label):
    net=fader_null.peer_models(children);device=next(net.parameters()).device;end=out/"endpoint.json";ep=read(end)
    if ep["plan_sha256"]!=digest:raise ValueError("Wrong trained endpoint")
    heads=model.heads_from_checkpoint(p,out/"student.pt",ep["checkpoint_sha256"],digest,device)
    static=model.load_static(p,device);tracks=children[0]
    if label=="development":
        v=p["valid"];manifest=data.load_manifest(v["path"],expected_split="valid",expected_sha256=v["sha256"],verify_audio_hashes=False);tracks={x.track_id:x for x in manifest.tracks}
    folder=out/label;folder.mkdir(exist_ok=True)
    for i,item in enumerate(p[label]):
        allowed(p);f=folder/f"{i:03}.json";ident=dict(item=item,plan_sha256=digest,endpoint_sha256=sha(end),device=str(device))
        with record_lock(f.with_suffix(".lock")):
            if f.is_file():
                if any(read(f)[k]!=v for k,v in ident.items()):raise ValueError("Stale memory head song")
                continue
            track=tracks[item["id"]];check_track(track,item);media=source.recording(track)
            song,=measure(net,media["mixture"][None],{s:media[s][None] for s in fader_null.SOURCES},0,static,heads,device)
            guards=[]
            for at in (item["offsets"][0],item["offsets"][-1]):
                allowed(p);n=p["warmup_samples"]+p["scored_samples"];local={k:v[...,at:at+n] for k,v in media.items()}
                m,refs=source.views(local,True);solo,absent=measure(net,m[1:],{s:v[1:] for s,v in refs.items()},p["warmup_samples"],static,heads,device)
                guards.append(dict(offset=at,solo=solo,absent=absent))
            save(f,ident|dict(song=song,guards=guards,media_sha256={k:track.files[k].sha256 for k in media}))
            del media,local,m,refs
        print(label,i+1,item["artist"],flush=True)


def report(p,digest,out):
    ep=read(out/"endpoint.json");panels={};corpora={};files={};coverage={}
    if ep["plan_sha256"]!=digest or ep["checkpoint_sha256"]!=sha(out/"student.pt"):raise ValueError("Invalid memory endpoint")
    pairs=tuple((a,b) for a in model.ARMS for b in ("parent","static"))+(("distilled","supervised"),("static","parent"))
    for label in ("development","transfer"):
        docs=[]
        for i,item in enumerate(p[label]):
            f=out/label/f"{i:03}.json";x=read(f)
            if x["plan_sha256"]!=digest or x["item"]!=item or x["endpoint_sha256"]!=sha(out/"endpoint.json") or x["device"]!="cuda:0":raise ValueError("Incomplete memory evaluation")
            docs.append(x);files[label+"/"+f.name]=sha(f)
        panels[label]=comparison.cohort(docs,p["seed"],comparisons=pairs)
        corpora[label]={root:{a+"_vs_"+b:float(np.mean([value for doc in docs if doc["item"]["root"]==root and (value:=comparison.per_artist(doc,a,b)["bass"]) is not None])) for a,b in pairs} for root in sorted({doc["item"]["root"] for doc in docs})}
        coverage[label]=dict(songs=len(docs),frames=sum(x["song"]["frames"] for x in docs))
    def ge(v,floor):return v["mean"] is not None and v["mean"]>=floor
    criteria={};qualified={}
    for a in model.ARMS:
        tab=panels["transfer"][a+"_vs_parent"];dev=panels["development"][a+"_vs_parent"];baseline=panels["transfer"][a+"_vs_static"]["bass"]
        opts=dict(bass=ge(tab["bass"],.10) and tab["bass"]["ci95"][0]>0,beats_static=baseline["ci95"][0] is not None and baseline["ci95"][0]>0,
             other=ge(tab["other"],0),four_stems=ge(tab["four_stems"],0),development=ge(dev["bass"],0),solo=ge(tab["solo"],-.10),absent=ge(tab["absent"],-.10))
        criteria[a]=opts;qualified[a]=all(opts.values())
    benefit=panels["transfer"]["distilled_vs_supervised"]["bass"]["ci95"][0]
    save(out/"result.json",dict(plan_sha256=digest,endpoint_sha256=sha(out/"endpoint.json"),panels=panels,corpus_bass=corpora,files=files,criteria=criteria,
        qualified_arms=qualified,teacher_benefit=benefit is not None and benefit>0,qualifies=any(qualified.values()),coverage=coverage,fit_device="cuda:0"))
    print("Memory heads",qualified,"teacher advantage lower bound",benefit,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("stage",choices=("fit","replay","score","report"));cli.add_argument("--panel",choices=("development","transfer"))
    cli.add_argument("--plan",type=Path,required=True);cli.add_argument("--sha256",required=True);cli.add_argument("--output",type=Path,required=True)
    a=cli.parse_args();p=read(a.plan)
    if sha(a.plan)!=a.sha256 or p["schema"]!="memory-conditioned-bass-v1" or (a.stage=="score")!=(a.panel is not None) or any(
       sha(f)!=h for f,h in (p["source_bindings"]|p["input_bindings"]).items()):raise ValueError("Changed plan, data, source or arguments")
    allowed(p);a.output.mkdir(parents=True,exist_ok=True)
    if a.stage=="report":report(p,a.sha256,a.output);return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError("Registered training GPU unavailable")
    configure(p["seed"],"cuda")
    if runtime("cuda")!=p["training_runtime"]:raise ValueError("Changed GPU runtime")
    children=systems(p,"cuda")
    if a.stage=="score":assess(p,a.sha256,a.output,children,a.panel)
    else:
        with record_lock(a.output/"fit.lock"):fit(p,a.sha256,a.output,children,a.stage=="replay")


if __name__=="__main__":main()
