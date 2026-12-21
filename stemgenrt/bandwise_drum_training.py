"""Fit bounded two-pass Bass blends and assess both against the already trained global teacher."""
import argparse
import os
from pathlib import Path

import torch

from . import bandwise_drum_blend as model,checkpoint,conditioned_bass_confirmation as independent,data
from . import drum_conditioned_report as comparison,drum_conditioned_training as source,fader_null
from .joint_residual_training import check_track,read_audio
from .joint_teacher_training import configure,runtime
from .peer_readout_training import allowed,read,record_lock,save,sha
from .vocal_symmetry_training import systems


@torch.inference_mode()
def artist_stats(p,digest,net,track,item,index,global_gain,device,seen):
    zeros=lambda *shape:torch.zeros(*shape,device=device,dtype=torch.float64)
    gram=zeros(3,40,40);rhs=zeros(3,40,2);normal=zeros(3,3);counts=[0,0,0]
    for j,passage in enumerate(item["passages"]):
        allowed(p);at=passage["offset"];media=read_audio(track,at,p,seen);mix,truth=source.views(media,j in (0,len(item["passages"])-1))
        b,d,v,delta,gate=model.parents(net,mix,device);phase=(index+j)%8
        for left,features in model.chunks(b,d,delta,gate,device):
            n=features.shape[-1];lo=max(p["warmup_samples"]-left,0);lo+=(phase-(left+lo))%8
            if lo>=n:continue
            sl=slice(left+lo,left+n,8);x=features[...,lo::8].double().transpose(2,3).flatten(1,2)
            m,bs,dr,vo,de,g,tb,to=[w[...,sl].to(device) for w in (mix,b,d,v,delta,gate,truth["bass"],truth["other"])]
            grown=bs+global_gain*(g[:,None]*de);rem=m-((dr+grown)+vo);old=m-((dr+bs)+vo)
            y=torch.stack(((tb.double()-grown.double()).flatten(1),(rem.double()-to.double()).flatten(1)),2)
            count=len(mix);gram[:count]+=x.transpose(1,2)@x;rhs[:count]+=x.transpose(1,2)@y
            normal[:count]+=torch.stack(((tb.double()-bs).square().sum((1,2)),(old.double()-to).square().sum((1,2)),m.double().square().sum((1,2))),1)
            for k in range(count):counts[k]+=x.shape[1]
    total=zeros(40,40);result=zeros(40)
    for k,weight in enumerate((.8,.1,.1)):
        floor=(normal[k,2]*1e-4).clamp_min(1e-12);wb=.8/normal[k,0].maximum(floor);wo=.2/normal[k,1].maximum(floor)
        total+=weight*(wb+wo)*gram[k];result+=weight*(wb*rhs[k,:,0]+wo*rhs[k,:,1])
    values={"gram":total.cpu(),"rhs":result.cpu()}
    return dict(plan_sha256=digest,item=item,device=str(device),values=values,state_sha256=checkpoint.state_sha256(values),counts=counts)


def fit(p,digest,out,children,replay):
    net=fader_null.peer_models(children);device=next(net.parameters()).device
    if device.type!="cuda":raise RuntimeError("Fit the bounded blends on the registered GPU")
    gain=model.teacher_gain(p,device);gram=torch.zeros(40,40,dtype=torch.float64,device=device);rhs=gram[0].clone()
    folder=out/"artists";folder.mkdir(exist_ok=True);seen=set();files={}
    for i,item in enumerate(p["fit"]):
        allowed(p);track=children[0][item["id"]];check_track(track,item);f=folder/f"{i:03}.pt"
        if not f.exists():
            if replay:raise ValueError("Missing blend fitting artist")
            checkpoint._atomic_save(f,artist_stats(p,digest,net,track,item,i,gain,device,seen))
        x=torch.load(f,map_location="cpu",weights_only=True)
        if x["item"]!=item or x["plan_sha256"]!=digest or x["device"]!=str(device) or x["state_sha256"]!=checkpoint.state_sha256(x["values"]):raise ValueError("Changed artist statistics")
        files[f.name]=sha(f);gram+=x["values"]["gram"].to(device)/len(p["fit"]);rhs+=x["values"]["rhs"].to(device)/len(p["fit"])
        print("fit",i+1,item["artist"],flush=True)
    allowed(p);project=torch.eye(10,dtype=torch.float64,device=device).repeat_interleave(4,dim=0)
    fixed,first=model.solve(project.T@gram@project,project.T@rhs,gain);conditional,second=model.solve(gram,rhs,gain)
    weights={"bands":fixed.repeat_interleave(4).cpu(),"context":conditional.cpu()};state=checkpoint.state_sha256(weights);path=out/"blend.pt"
    if path.exists() or replay:
        saved=torch.load(path,map_location="cpu",weights_only=True)
        if saved["state_sha256"]!=state or saved["plan_sha256"]!=digest or saved["files"]!=files:raise ValueError("Recovered blend weights differ")
    else:
        checkpoint._atomic_save(path,dict(schema=p["schema"],plan_sha256=digest,device=str(device),peers=p["peers"],teacher=p["teacher"],
            files=files,global_gain=gain,weights=weights,state_sha256=state))
    end=dict(plan_sha256=digest,checkpoint_sha256=sha(path),state_sha256=state,files=files,iterations=dict(bands=first,context=second),global_gain=gain,device=str(device))
    if replay:
        if read(out/"endpoint.json")!=end:raise ArithmeticError("Blend recovery differs")
        save(out/"recovery-verification.json",dict(plan_sha256=digest,endpoint_sha256=sha(out/"endpoint.json"),identical_coefficients=True,device=str(device)))
    else:save(out/"endpoint.json",end)
    print("Blend ranges",{k:[float(v.min()),float(v.max())] for k,v in weights.items()},flush=True)


@torch.inference_mode()
def measure(net,mix,truth,start,gain,weights,device):
    b,d,v,delta,gate=model.parents(net,mix,device)
    zero=lambda *shape:torch.zeros(*shape,device=device,dtype=torch.float64)
    mass=zero(len(mix));signal=zero(len(mix),4);errors={k:zero(len(mix),4) for k in ("parent","teacher",*model.ARMS)};closure={k:0. for k in errors}
    theta=torch.stack([weights[k].float()-gain for k in model.ARMS])
    for left,features in model.chunks(b,d,delta,gate,device):
        cut=max(start-left,0);n=features.shape[-1]
        if cut>=n:continue
        sl=slice(left+cut,left+n);m,bs,dr,vo,de,g=[w[...,sl].to(device) for w in (mix,b,d,v,delta,gate)]
        teacher=bs+gain*(g[:,None]*de);corrections=torch.einsum("bcft,af->abct",features[...,cut:],theta)
        ref=torch.stack([truth[k][...,sl].to(device) for k in fader_null.SOURCES],1).double();signal+=ref.square().sum((2,3));mass+=m.double().square().sum((1,2))
        for role,chosen in zip(errors,(bs,teacher,teacher+corrections[0],teacher+corrections[1]),strict=True):
            pred=torch.stack((dr,chosen,vo,m-((dr+chosen)+vo)),1).double();errors[role]+=(pred-ref).square().sum((2,3))
            closure[role]=max(closure[role],float((pred.sum(1)-m).abs().max()))
    if max(closure.values())>2e-6:raise ArithmeticError("Band corrections lost mixture closure")
    return [dict(frames=mix.shape[-1]-start,signal=signal[i].tolist(),mix_energy=float(mass[i]),errors={k:q[i].tolist() for k,q in errors.items()},closure=closure) for i in range(len(mix))]


def assess(p,digest,out,children,label):
    net=fader_null.peer_models(children);device=next(net.parameters()).device;ep=out/"endpoint.json";end=read(ep)
    weights=model.load_weights(p,out/"blend.pt",end["checkpoint_sha256"],digest,device);gain=model.teacher_gain(p,device)
    tracks=children[0]
    if label=="development":
        ref=p["valid"];manifest=data.load_manifest(ref["path"],expected_split="valid",expected_sha256=ref["sha256"],verify_audio_hashes=False)
        tracks={t.track_id:t for t in manifest.tracks}
    folder=out/label;folder.mkdir(exist_ok=True)
    for i,item in enumerate(p[label]):
        allowed(p);file=folder/f"{i:03}.json";identity=dict(item=item,plan_sha256=digest,endpoint_sha256=sha(ep),device=str(device))
        with record_lock(file.with_suffix(".lock")):
            if file.exists():
                if any(read(file)[k]!=v for k,v in identity.items()):raise ValueError("Changed saved song")
                continue
            track=tracks[item["id"]];check_track(track,item);media=source.recording(track)
            song,=measure(net,media["mixture"][None],{s:media[s][None] for s in fader_null.SOURCES},0,gain,weights,device);guards=[]
            for at in (item["offsets"][0],item["offsets"][-1]):
                allowed(p);n=p["warmup_samples"]+p["scored_samples"];local={k:v[...,at:at+n] for k,v in media.items()}
                views,truth=source.views(local,True);solo,absent=measure(net,views[1:],{s:v[1:] for s,v in truth.items()},p["warmup_samples"],gain,weights,device)
                guards.append(dict(offset=at,solo=solo,absent=absent))
            save(file,identity|dict(song=song,guards=guards,media_sha256={k:track.files[k].sha256 for k in media}))
            del media,local,views,truth
        print(label,i+1,item["artist"],flush=True)


def report(p,digest,out):
    ep=out/"endpoint.json";end=read(ep);files={};panels={};intervals={};coverage={}
    if end["plan_sha256"]!=digest or end["checkpoint_sha256"]!=sha(out/"blend.pt"):raise ValueError("Changed blend endpoint")
    pairs=tuple((arm,other) for arm in model.ARMS for other in ("parent","teacher"))+(("context","bands"),("teacher","parent"))
    for label in ("development","transfer"):
        docs=[]
        for i,item in enumerate(p[label]):
            f=out/label/f"{i:03}.json";x=read(f)
            if x["plan_sha256"]!=digest or x["endpoint_sha256"]!=sha(ep) or x["item"]!=item or x["device"]!="cuda:0":raise ValueError("Incomplete artist evidence")
            files[label+"/"+f.name]=sha(f);docs.append(x)
        panels[label]=comparison.cohort(docs,p["seed"],comparisons=pairs);intervals[label]={}
        for arm in model.ARMS:
            groups={root:[v for d in docs if d["item"]["root"]==root and (v:=comparison.per_artist(d,arm,"teacher")["bass"]) is not None] for root in sorted({d["item"]["root"] for d in docs})}
            intervals[label][arm]=independent.summarize(groups,p["seed"])
        coverage[label]=dict(songs=len(docs),frames=sum(v["song"]["frames"] for v in docs))
    def ge(tab,key,x):return tab[key]["mean"] is not None and tab[key]["mean"]>=x
    criteria={};qualified={}
    for arm in model.ARMS:
        tab=panels["transfer"][arm+"_vs_teacher"];orig=panels["transfer"][arm+"_vs_parent"];dev=panels["development"][arm+"_vs_teacher"];family=intervals["transfer"][arm]
        opts=dict(gain=ge(tab,"bass",.04) and family["ci975"][0]>0,other=ge(tab,"other",-.02),four=ge(tab,"four_stems",0),solo=ge(tab,"solo",-.05),absent=ge(tab,"absent",-.05),
            parent_bass=ge(orig,"bass",.10) and orig["bass"]["ci95"][0]>0,parent_other=ge(orig,"other",0),parent_four=ge(orig,"four_stems",0),parent_solo=ge(orig,"solo",-.10),parent_absent=ge(orig,"absent",-.10),
            development=ge(dev,"bass",0))
        criteria[arm]=opts;qualified[arm]=all(opts.values())
    lower=panels["transfer"]["context_vs_bands"]["bass"]["ci95"][0]
    save(out/"result.json",dict(plan_sha256=digest,endpoint_sha256=sha(ep),panels=panels,familywise=intervals,coverage=coverage,files=files,
       qualifies=any(qualified.values()),qualified_arms=qualified,criteria=criteria,context_benefit=lower is not None and lower>0,fit_device=end["device"]))
    print("Band blends",qualified,"context lower",lower,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("stage",choices=("fit","replay","score","report"));cli.add_argument("--panel",choices=("development","transfer"))
    cli.add_argument("--plan",required=True,type=Path);cli.add_argument("--sha256",required=True);cli.add_argument("--output",required=True,type=Path)
    a=cli.parse_args();p=read(a.plan)
    if sha(a.plan)!=a.sha256 or p["schema"]!="bandwise-two-pass-bass-v1" or (a.stage=="score")!=(a.panel is not None) or any(
        sha(f)!=v for f,v in (p["source_bindings"]|p["input_bindings"]).items()):raise ValueError("Changed blend plan, source or inputs")
    allowed(p);a.output.mkdir(parents=True,exist_ok=True)
    if a.stage=="report":report(p,a.sha256,a.output);return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError("Registered training GPU unavailable")
    configure(p["seed"],"cuda")
    if runtime("cuda")!=p["training_runtime"]:raise ValueError("Changed CUDA runtime")
    children=systems(p,"cuda")
    if a.stage=="score":assess(p,a.sha256,a.output,children,a.panel)
    else:
        with record_lock(a.output/"fit.lock"):fit(p,a.sha256,a.output,children,a.stage=="replay")


if __name__=="__main__":main()
