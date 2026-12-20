"""Fit matched single-pass Bass filters to ordinary labels and a frozen drum-conditioned teacher."""
import argparse
import os
from pathlib import Path

import torch

from . import checkpoint,data,drum_conditioned_bass as cascade,drum_conditioned_training as original
from . import drum_conditioned_report as compare,fader_null,single_pass_bass as student
from .joint_residual_training import check_track,read_audio
from .joint_teacher_training import configure,runtime
from .peer_readout_training import allowed,read,record_lock,save,sha
from .vocal_symmetry_training import systems


def fitted_artist(p,item,net,track,index,teacher_weight,device,seen):
    width=student.WIDTH
    zero=lambda *shape:torch.zeros(*shape,dtype=torch.float64,device=device)
    gram=zero(3,width,width);cross=zero(3,width,3);normal=zero(3,3);counts=[0,0,0];signatures={}
    for j,passage in enumerate(item["passages"]):
        allowed(p);at=passage["offset"];audio=read_audio(track,at,p,seen)
        use_guard=j in (0,len(item["passages"])-1);mix,truth=original.views(audio,use_guard)
        b,d,v,vectors=cascade.outputs(net,mix,device,truth["drums"] if p["teacher"]["arm"]=="reference_drums" else None)
        teacher=vectors[p["teacher"]["arm"]]*teacher_weight
        del vectors
        shift=(index+j)%8
        for left,features in student.blocks(mix,b,d,device):
            lo=max(p["warmup_samples"]-left,0)
            lo+=(shift-(left+lo))%8
            if lo>=features.shape[-1]:continue
            pick=slice(left+lo,left+features.shape[-1],8)
            selected=features[...,lo::8].double().permute(0,1,3,2).flatten(1,2)
            parent=b[...,pick].to(device);mixture=mix[...,pick].to(device)
            other=mixture-((d[...,pick].to(device)+parent)+v[...,pick].to(device))
            target_b=(truth["bass"][...,pick].to(device).double()-parent.double()).flatten(1)
            target_o=(other.double()-truth["other"][...,pick].to(device).double()).flatten(1)
            target_t=teacher[...,pick].to(device).double().flatten(1)
            target=torch.stack((target_b,target_o,target_t),2)
            n=len(mix)
            gram[:n]+=selected.transpose(1,2)@selected
            cross[:n]+=selected.transpose(1,2)@target
            normal[:n]+=torch.stack((target_b.square().sum(1),target_o.square().sum(1),mixture.double().square().sum((1,2))),1)
            for k in range(n):counts[k]+=selected.shape[1]
        signatures[str(at)]=checkpoint.state_sha256({"teacher_pass":teacher[...,p["warmup_samples"]:]})
    total=zero(width,width);rhs=zero(width,2)
    for k,rate in enumerate((.8,.1,.1)):
        floor=(1e-4*normal[k,2]).clamp_min(1e-12)
        wb=.8/normal[k,0].maximum(floor);wo=.2/normal[k,1].maximum(floor)
        total+=rate*(wb+wo)*gram[k]
        ordinary=wb*cross[k,:,0]+wo*cross[k,:,1]
        rhs[:,0]+=rate*ordinary
        rhs[:,1]+=rate*(.5*ordinary+.5*(wb+wo)*cross[k,:,2])
    return total,rhs,counts,signatures


def fit(p,digest,records,children,replay):
    net=fader_null.peer_models(children);device=next(net.parameters()).device
    if device.type!="cuda":raise RuntimeError("Waveform student fitting requires CUDA")
    t=p["teacher"];previous=read(t["plan_path"])
    teacher=cascade.calibrated(previous,t["checkpoint_path"],t["checkpoint_sha256"],device,plan_sha256=t["plan_sha256"])
    teacher_weight=float(teacher[t["arm"]])
    folder=records/"artists";folder.mkdir(exist_ok=True)
    g=torch.zeros(student.WIDTH,student.WIDTH,device=device,dtype=torch.float64)
    h=torch.zeros(student.WIDTH,2,device=device,dtype=torch.float64)
    files={};seen=set()
    for i,item in enumerate(p["fit"]):
        allowed(p);track=children[0][item["id"]];check_track(track,item)
        f=folder/f"{i:03}.pt"
        if not f.exists():
            if replay:raise ValueError("Missing saved fitting artist during replay")
            a,b,counts,sig=fitted_artist(p,item,net,track,i,teacher_weight,device,seen)
            matrices={"gram":a.cpu(),"rhs":b.cpu()}
            checkpoint._atomic_save(f,dict(artist=item["artist"],id=item["id"],plan_sha256=digest,device=str(device),
               counts=counts,teacher_waves=sig,matrices=matrices,state_sha256=checkpoint.state_sha256(matrices)))
        x=torch.load(f,map_location="cpu",weights_only=True);mat=x["matrices"]
        if (x["artist"]!=item["artist"] or x["id"]!=item["id"] or x["plan_sha256"]!=digest or x["device"]!="cuda:0" or
                x["state_sha256"]!=checkpoint.state_sha256(mat)):
            raise ValueError("Saved student fitting statistics changed")
        files[f.name]=sha(f);g+=mat["gram"].to(device)/len(p["fit"]);h+=mat["rhs"].to(device)/len(p["fit"])
        print("student fit",i+1,item["artist"],flush=True)
    allowed(p);coeff,reg=student.solve(g,h)
    if not torch.isfinite(coeff).all():raise ArithmeticError("The fitted Bass filter diverged")
    w={k:coeff[:,j].contiguous().cpu() for j,k in enumerate(student.ARMS)}
    state=checkpoint.state_sha256(w);f=records/"student.pt"
    if replay or f.exists():
        saved=torch.load(f,map_location="cpu",weights_only=True)
        if saved["state_sha256"]!=state or saved["statistics"]!=files or saved["plan_sha256"]!=digest:
            raise ArithmeticError("CUDA recovery produced different waveform weights")
    else:
        checkpoint._atomic_save(f,dict(schema=p["schema"],plan_sha256=digest,parents=p["peers"],teacher=t,training_device=str(device),
                   training_runtime=p["training_runtime"],statistics=files,weights=w,state_sha256=state))
    endpoint=dict(plan_sha256=digest,checkpoint_sha256=sha(f),state_sha256=state,files=files,teacher=t,device=str(device),
                  parameters_per_arm=student.WIDTH,regularization=[float(reg.min()),float(reg.max())])
    if replay:
        if read(records/"endpoint.json")!=endpoint:raise ArithmeticError("Different student endpoint")
        save(records/"recovery-verification.json",dict(plan_sha256=digest,endpoint_sha256=sha(records/"endpoint.json"),device=str(device),identical_coefficients=True))
    else:save(records/"endpoint.json",endpoint)
    print("Matched CUDA waveform students",state,flush=True)


@torch.inference_mode()
def measure(net,mix,truth,start,weights,device):
    b=cascade.stream(net["bass"],mix,device);d=cascade.stream(net["drums"],mix,device);v=cascade.stream(net["vocals"],mix,device)
    n=len(mix);z=lambda *s:torch.zeros(*s,device=device,dtype=torch.float64)
    signal=z(n,4);power=z(n)
    errs={k:z(n,4) for k in ("parent",*student.ARMS)};closure={k:0. for k in errs}
    theta=torch.stack([weights[k].float() for k in student.ARMS])
    for left,x in student.blocks(mix,b,d,device):
        lo=max(0,start-left)
        if lo>=x.shape[-1]:continue
        select=slice(left+lo,left+x.shape[-1]);m,bas,dr,vo=(w[...,select].to(device) for w in (mix,b,d,v))
        ref=torch.stack([truth[k][...,select].to(device) for k in fader_null.SOURCES],1).double()
        signal+=ref.square().sum((2,3));power+=m.double().square().sum((1,2))
        shifts=torch.einsum("bcft,af->abct",x[...,lo:],theta)
        for k,bs in zip(errs,(bas,bas+shifts[0],bas+shifts[1]),strict=True):
            rem=m-((dr+bs)+vo);pred=torch.stack((dr,bs,vo,rem),1).double()
            errs[k]+=(pred-ref).square().sum((2,3))
            closure[k]=max(closure[k],float((pred.sum(1)-m).abs().max()))
    if max(closure.values())>2e-6:raise ArithmeticError("Mixture closure failed")
    return [dict(frames=mix.shape[-1]-start,signal=signal[i].tolist(),mix_energy=float(power[i]),errors={k:v[i].tolist() for k,v in errs.items()},closure=closure) for i in range(n)]


def assess(p,digest,out,children,label):
    net=fader_null.peer_models(children);device=next(net.parameters()).device
    end=out/"endpoint.json";ep=read(end)
    if ep["plan_sha256"]!=digest:raise ValueError("Mismatched student endpoint")
    weights=student.load_weights(p,out/"student.pt",ep["checkpoint_sha256"],digest,device)
    tracks=children[0]
    if label=="development":
        v=p["valid"];doc=data.load_manifest(v["path"],expected_split="valid",expected_sha256=v["sha256"],verify_audio_hashes=False)
        tracks={t.track_id:t for t in doc.tracks}
    folder=out/label;folder.mkdir(exist_ok=True)
    for i,item in enumerate(p[label]):
        allowed(p);f=folder/f"{i:03}.json";ident=dict(item=item,plan_sha256=digest,endpoint_sha256=sha(end),device=str(device))
        with record_lock(f.with_suffix(".lock")):
            if f.exists():
                if any(read(f)[k]!=v for k,v in ident.items()):raise ValueError("Wrong existing student score")
                continue
            track=tracks[item["id"]];check_track(track,item);media=original.recording(track)
            whole,=measure(net,media["mixture"][None],{s:media[s][None] for s in fader_null.SOURCES},0,weights,device)
            guards=[]
            for at in (item["offsets"][0],item["offsets"][-1]):
                allowed(p);n=p["warmup_samples"]+p["scored_samples"];local={k:v[...,at:at+n] for k,v in media.items()}
                m,refs=original.views(local,True);solo,absent=measure(net,m[1:],{k:v[1:] for k,v in refs.items()},p["warmup_samples"],weights,device)
                guards.append(dict(offset=at,solo=solo,absent=absent))
            save(f,ident|dict(song=whole,guards=guards,media_sha256={k:track.files[k].sha256 for k in media}))
            del media,local,m,refs
        print(label,i+1,item["artist"],flush=True)


def report(p,digest,out):
    end=out/"endpoint.json";ep=read(end);panels={};files={};coverage={}
    if ep["plan_sha256"]!=digest or ep["checkpoint_sha256"]!=sha(out/"student.pt"):raise ValueError("Invalid student calibration")
    pairs=(("distilled","parent"),("supervised","parent"),("distilled","supervised"))
    for label in ("development","transfer"):
        docs=[]
        for i,item in enumerate(p[label]):
            f=out/label/f"{i:03}.json";row=read(f)
            if row["plan_sha256"]!=digest or row["endpoint_sha256"]!=sha(end) or row["item"]!=item or row["device"]!="cuda:0":raise ValueError("Incomplete artist")
            docs.append(row);files[label+"/"+f.name]=sha(f)
        panels[label]=compare.cohort(docs,p["seed"],comparisons=pairs);coverage[label]=dict(songs=len(docs),frames=sum(v["song"]["frames"] for v in docs))
    def val(group,k,low=False):
        n=group[k]["ci95"][0] if low else group[k]["mean"]
        return -float("inf") if n is None else n
    criteria={};qualifies={}
    for arm in student.ARMS:
        tab=panels["transfer"][arm+"_vs_parent"];dev=panels["development"][arm+"_vs_parent"]
        checks=dict(bass=val(tab,"bass")>=.10 and val(tab,"bass",True)>0,other=val(tab,"other")>=0,four_stems=val(tab,"four_stems")>=0,
                    development=val(dev,"bass")>=0,solo=val(tab,"solo")>=-.10,absent=val(tab,"absent")>=-.10)
        criteria[arm]=checks;qualifies[arm]=all(checks.values())
    benefit=val(panels["transfer"]["distilled_vs_supervised"],"bass",True)>0
    save(out/"result.json",dict(plan_sha256=digest,endpoint_sha256=sha(end),panels=panels,files=files,coverage=coverage,criteria=criteria,
        qualifies=any(qualifies.values()),qualified_arms=qualifies,teacher_benefit=benefit,fit_device="cuda:0",teacher=p["teacher"]))
    print(qualifies,"teacher benefit",benefit,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("fit","replay","score","report"));cli.add_argument("--panel",choices=("development","transfer"))
    cli.add_argument("--plan",required=True,type=Path);cli.add_argument("--sha256",required=True);cli.add_argument("--output",required=True,type=Path)
    a=cli.parse_args();p=read(a.plan)
    if sha(a.plan)!=a.sha256 or p["schema"]!="single-pass-conditioned-bass-v1" or (a.stage=="score")!=(a.panel is not None) or any(
            sha(f)!=h for f,h in (p["source_bindings"]|p["input_bindings"]).items()):raise ValueError("Changed student plan, sources, inputs or arguments")
    allowed(p);a.output.mkdir(exist_ok=True,parents=True)
    if a.stage=="report":report(p,a.sha256,a.output);return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"] or not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError("Registered GPU unavailable")
    configure(p["seed"],"cuda")
    if runtime("cuda")!=p["training_runtime"]:raise ValueError("Wrong registered CUDA runtime")
    children=systems(p,"cuda")
    if a.stage=="score":assess(p,a.sha256,a.output,children,a.panel)
    else:
        with record_lock(a.output/"fit.lock"):fit(p,a.sha256,a.output,children,a.stage=="replay")

if __name__=="__main__":main()
