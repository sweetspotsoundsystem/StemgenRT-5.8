"""Protect natural studio and commercial vocal errors during mixed-domain Adam updates."""
from functools import partial
import sys
from types import SimpleNamespace

import torch

from . import accompaniment_invariant_vocals as remix, bass_mask_pilot as paired, commercial_remix_domain_training as domain
from . import continued_accompaniment_vocals as continued, fader_null, fader_training, parallel_vocal_regret as joint
from . import residual_vocal, shrinkage_catalogues as catalogue, source_consistency, stereo_wiener_training as study
from . import task_trained_drums as physical, vocal_correction_shrinkage as shrink
from .joint_residual_training import check_track,read_audio
from .peer_readout_training import allowed,read,save,sha

RECIPE=paired.PairedHeadRecipe("dual-domain-vocal-guard-v1",("commercial_replay","dual_vocal_guard"),("commercial_vocal_guard",))
STEPS,LR=domain.STEPS,domain.LR
ORIGIN="dual_domain_vocal_guard"
INCUMBENT=domain.INCUMBENT
SCORE_PANELS=("development","transfer","commercial","reference_level")
parameters=remix.parameters
TOL=5e-5


def normalize(grad):
    length=torch.linalg.vector_norm(grad)
    return grad/length.clamp_min(1e-30) if length.item()>1e-30 else torch.zeros_like(grad)


def closest_step(raw, directions):
    """Project onto two closed half-spaces with unit or zero normal vectors."""
    if raw.ndim!=1 or directions.shape!=(2,raw.numel()) or directions.dtype!=raw.dtype or raw.dtype!=torch.float64:
        raise ValueError("Require a double displacement and two normalized gradient rows")
    first,second=directions.unbind()
    slopes=directions@raw
    if slopes.max().item()<=0:return raw,0
    first_face=raw-slopes[0]*first
    second_face=raw-slopes[1]*second
    # Orthogonalize the two constraint normals before projecting onto their shared boundary.
    ortho=second-torch.dot(second,first)*first
    length=torch.linalg.vector_norm(ortho)
    inside=first_face
    if length.item()>1e-12:
        direction=ortho/length
        inside=first_face-torch.dot(direction,first_face)*direction
    candidates=torch.stack((first_face,second_face,inside,torch.zeros_like(raw)))
    error=torch.linalg.vector_norm(raw)*1e-11
    feasible=(directions@candidates.T).amax(0)<=error
    distance=(candidates-raw).square().sum(1).masked_fill(~feasible,float("inf"))
    selected=int(distance.argmin().item())
    return candidates[selected],1+selected


def anchor_gradients(p,tracks,base,student,addr,commercial,loader,seen):
    device=next(base.parameters()).device
    if device.type!="cuda":raise RuntimeError("Training anchor gradients require CUDA")
    warm=p["warmup_samples"];t=tracks[addr["id"]];check_track(t,addr)
    original=read_audio(t,addr["offset"],p|{"scored_samples":p["train_scored_samples"]},seen)
    local=loader(commercial)
    voices=torch.stack([v["vocals"] for v in (original,local)]).to(device)
    waves=torch.stack([v["mixture"] for v in (original,local)])
    voices=voices[...,warm:];m=waves[...,warm:].to(device)
    with torch.no_grad():
        d,b0,_,v,_=residual_vocal.base_signals(base,waves,device,p["teacher_gain"]);inputs=(waves-((d+b0)+v)).to(device)
        v0=v[...,warm:].to(device);w=waves.to(device)
        activity,_=shrink.activity(w,v.to(device),torch.zeros((3,2,15),device=device,dtype=torch.float64))
        fraction=activity[:,warm//128:];knots=torch.full((3,),.75,device=device,dtype=torch.float64)
        child=student["vocals"];emitted=source_consistency.render_bass(child,inputs,warm)
    named=parameters(student);weights=tuple(named.values())
    def power(w):return w.double().reshape(w.shape[0],2,-1,4096).square().mean((1,3))
    with physical.input_gradient(child):
        differentiable=source_consistency.render_bass(child,inputs,warm)
        y=joint.deployed_vocal(m,v0,emitted+(differentiable-differentiable.detach()),fraction,knots)
        values=(power(y-voices)+(.001*power(m)).clamp_min(1e-10)).log().mean(1)
        directions=[]
        for i in range(2):
            gradients=torch.autograd.grad(values[i],weights,retain_graph=i==0)
            directions.append(normalize(torch.cat([v.detach().reshape(-1) for v in gradients]).double()))
    gradients=torch.stack(directions)
    if not torch.isfinite(gradients).all() or gradients.device!=device:raise ValueError("Invalid domain anchor gradient")
    return weights,gradients


@torch.no_grad()
def guard(weights,before,directions,apply):
    device=before.device
    if device.type!="cuda" or directions.device!=device:raise RuntimeError("Adam displacement projection requires CUDA")
    after=torch.cat([w.detach().reshape(-1) for w in weights])
    raw=after.double()-before.double();length=torch.linalg.vector_norm(raw)
    proposal=directions@raw;chosen,face=closest_step(raw,directions)
    def assign(vector):
        for w,v in zip(weights,torch.split(vector,[w.numel() for w in weights]),strict=True):w.copy_(v.view_as(w))
    actual=raw;fallback=False
    if apply and face:
        rounded=(before.double()+chosen).float()
        actual=rounded.double()-before.double()
        if (directions@actual).max().item()>TOL*length.item()+1e-30:
            rounded=before;actual=torch.zeros_like(raw);fallback=True
        assign(rounded)
    denom=length.clamp_min(1e-30)
    slopes=(directions@actual)/denom
    if apply and slopes.max().item()>TOL+1e-15:raise ArithmeticError("Rounded step increased an anchor past its tolerance")
    return dict(face=face,applied=apply,fallback=fallback,proposed_relative_slopes=(proposal/denom).tolist(),
                actual_relative_slopes=slopes.tolist(),step_norm=length.item(),relative_change=(torch.linalg.vector_norm(actual-raw)/denom).item())


def previous(p):
    old=domain.previous(p,schema=RECIPE.schema);ref=p["domain_control"]
    if any(sha(ref[k])!=ref[k+"_sha256"] for k in ("plan","result","checkpoint","native")):
        raise ValueError("Changed mixed-domain reference")
    src=read(ref["plan"])
    if (src["schema"]!=domain.RECIPE.schema or ref["arm"]!=domain.RECIPE.arms[1] or
            any(src[k]!=p[k] for k in ("continued_source","studio_control","commercial_training","commercial_held","schedule","lr","seed","steps"))):
        raise ValueError("Vocal guards must replay the mixed-domain experiment")
    return old


def step(p,tracks,base,students,opts,address,seen,*,incumbent,loader):
    allowed(p);device=next(base.parameters()).device
    if device.type!="cuda" or p["fit_device"]!="cuda":raise RuntimeError("Mixed-domain training requires CUDA")
    studio={k:v for k,v in address.items() if k!="commercial"};commercial=address["commercial"]
    views,arms,guards={},{},{}
    for arm,student in students.items():
        if commercial is not None:
            weights,directions=anchor_gradients(p,tracks,base,student,studio,commercial,loader,seen)
            before=torch.cat([w.detach().reshape(-1) for w in weights])
        applied=remix.step(p,tracks,base,{arm:student},{arm:opts[arm]},commercial or studio,seen,incumbent=incumbent,
                           supervised_only=True,source_sha=p["continued_source"]["checkpoint_sha256"],audio_loader=loader if commercial is not None else None)
        arms[arm]=applied["arms"][arm]
        views[arm]={k:applied[k] for k in ("audio_sha256","incumbent_sha256","accompaniment_scale","common_output_scale")}
        if commercial is not None:guards[arm]=guard(weights,before,directions,arm==RECIPE.arms[1])
    return dict(address=address,training_device=str(device),source_checkpoint_sha256=p["continued_source"]["checkpoint_sha256"],
                views=views,arms=arms,domain_guard=guards)


def train(p,digest,out,children,*,replay):
    peers=fader_null.peer_models(children);inc=continued.starting(p,peers,schema=RECIPE.schema);names=parameters(peers)
    initial={"vocals."+k:v.detach() for k,v in inc.named_parameters() if "vocals."+k in names}
    code=SimpleNamespace(RECIPE=RECIPE,LR=LR,STEPS=STEPS,parameters=parameters,step=partial(step,incumbent=inc,loader=domain.CommercialCrops(p)),
                         deploy=partial(deploy,p|{"active_digest":digest}))
    fader_training.fit(p,digest,out,children,STEPS,replay=replay,protocol=code,initial_heads=initial)


deploy=partial(continued.deploy,method=sys.modules[__name__])
donors=partial(continued.donors,method=sys.modules[__name__])
streaming_session=partial(continued.streaming_session,method=sys.modules[__name__])
assess=partial(domain.assess,method=sys.modules[__name__],catalogue_labels=("commercial","reference_level"))


def criteria(panels):
    a=RECIPE.arms[1];b=RECIPE.arms[0];top=panels["reference_level"];base=top[a+"_vs_"+INCUMBENT];plain=top[a+"_vs_"+b]
    old=panels["commercial"];reused=old[a+"_vs_"+INCUMBENT];studio=panels["transfer"][a+"_vs_"+INCUMBENT]
    def ge(t,k,v):return t[k]["mean"] is not None and t[k]["mean"]>=v
    v=base["vocals"];low=v["by_stratum"].get("lower_vocal_level")
    return dict(coverage=all(v["artists"].get(k,0)>=48 for k in ("lower_vocal_level","higher_vocal_level")),
        vs_ordinary_vocals=ge(plain,"vocals",.006) and plain["vocals"]["ci975"][0]>0,vs_ordinary_other=ge(plain,"other",-.012),
        vs_ordinary_four=ge(plain,"four_stems",-.002) and plain["four_stems"]["ci95"][0]>=-.006,
        joint_vocals=ge(base,"vocals",0) and v["ci95"][0]>=-.010 and low is not None and low>=-.005,
        joint_other=ge(base,"other",.020) and base["other"]["ci95"][0]>0,joint_four=ge(base,"four_stems",.004) and base["four_stems"]["ci95"][0]>0,
        previous_commercial=ge(reused,"vocals",-.003) and ge(reused,"other",.020) and ge(reused,"four_stems",.004) and ge(old[a+"_vs_"+b],"vocals",.003),
        studio=ge(studio,"vocals",-.004) and ge(studio,"other",-.005) and ge(studio,"four_stems",-.003),
        intervention=all(t[k]["mean"] is None or ge(t,k,-.05) for t in (base,reused,studio) for k in study.KINDS[1:]),
        stems=all(t["drums"]["mean"]==t["bass"]["mean"]==0 for t in (base,reused,studio)),per_hop_bounds=True)


def report(p,d,out):
    ref=p["domain_control"];old=torch.load(ref["checkpoint"],map_location="cpu",weights_only=True);cur=torch.load(out/"paired.pt",map_location="cpu",weights_only=True)
    plain,a=RECIPE.arms;b=ref["arm"]
    if old["arms"][b]["state_sha256"]!=cur["arms"][plain]["state_sha256"]:raise ValueError("Ordinary commercial endpoint changed")
    cases=[]
    for x,y in zip(cur["history"],old["history"],strict=True):
        if x["address"]!=y["address"] or x["arms"][plain]!=y["arms"][b] or x["views"][plain]!=y["views"][b] or x["views"][a]!=x["views"][plain]:
            raise ValueError("Ordinary commercial training or matched views changed")
        if x["address"]["commercial"] is not None:
            row=x["domain_guard"][a]
            if max(row["actual_relative_slopes"])>TOL+1e-15:raise ValueError("A domain anchor failed")
            cases.append(row)
    if len(cases)!=512:raise ValueError("Expected a guard on every commercial training update")
    arms=("parallel",INCUMBENT,*RECIPE.arms)
    pairs=[(u,v) for u in arms for v in ("teacher","parent")]+[(u,v) for u in RECIPE.arms for v in ("parallel",INCUMBENT)]
    pairs.extend([(a,plain),(INCUMBENT,"parallel"),("teacher","parent")])
    panels,files,cov,cert=study.summarize_results(p,d,out,arms,pairs)
    commercial,c2,f2,tails=catalogue.summarize(p,d,out,arms,pairs,labels=("commercial","reference_level"));panels.update(commercial)
    tests=criteria(panels);ok=all(tests.values())
    save(out/"result.json",dict(plan_sha256=d,endpoint_sha256=sha(out/"endpoint.json"),panels=panels,coverage=cov|c2,files=files|f2,certificates=cert,
        vocal_tails=tails,criteria={a:tests},qualified_arms={a:ok},qualifies=ok,fit_device="cuda:0",exact_commercial_replay=cur["arms"][plain]["state_sha256"],
        safeguard=dict(commercial_updates=len(cases),changed=sum(row["face"]!=0 for row in cases),quantization_fallbacks=sum(row["fallback"] for row in cases),
                       mean_relative_change=sum(row["relative_change"] for row in cases)/len(cases))))


if __name__=="__main__":joint.main(sys.modules[__name__])
