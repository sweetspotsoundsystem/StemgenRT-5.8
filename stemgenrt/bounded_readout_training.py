"""Fit matched shared and scale-specific same-hop corrections on a registered CUDA GPU."""
import argparse
from pathlib import Path
import torch
from . import bass_mask_pilot as paired,bass_vocal_coupling as output,bass_vocal_training as audio,bounded_readout as method,checkpoint
from .joint_teacher_training import configure
from .mask_teacher_training import render
from .peer_readout_training import allowed,read,record_lock,save,sha
from .vocal_symmetry_training import systems

OPTIONS={"recipe":method.RECIPE,"parameters":method.parameters}


def students(device):
    if device.type!="cuda" or not torch.cuda.is_available():
        raise ValueError("The bounded readout optimizer requires CUDA")
    models={role:method.BoundedReadout(role).to(device) for role in method.RECIPE.arms}
    optimizers={role:torch.optim.Adam(model.parameters(),lr=method.LR,foreach=False,capturable=True) for role,model in models.items()}
    return models,optimizers


def signatures(models,optimizers):
    result={}
    for k,model in models.items():
        slots=optimizers[k].state[model.coefficients]
        result[k]={"readout":checkpoint.state_sha256(method.parameters(model)),"adam":checkpoint.state_sha256(slots)}
    return result


def step(p,base,pair,models,optimizers,items,address,seen):
    allowed(p);device=next(pair.parameters()).device
    if device.type!="cuda" or p["fit_device"]!="cuda":raise ValueError("A research update requires the registered GPU")
    wave,bt,vt,ot,identity=audio.materialize(p,base,items,address,seen)
    w=p["warmup_samples"];wave=wave.to(device)
    bt,vt,ot=(x[...,w:].to(device) for x in (bt,vt,ot));mix=wave[...,w:]
    with torch.no_grad():
        b,v=output.emit(pair,wave,w)
        drums=render(base[2],wave,w)
    row={}
    for role,model in models.items():
        opt=optimizers[role];opt.zero_grad(set_to_none=True)
        bn,vn=model(mix,drums,b,v)
        loss,_=output.components(bn,vn,b,v,drums[:2],mix,bt,vt,ot,"coupled")
        if loss.device!=device or not torch.isfinite(loss):raise ArithmeticError("Invalid CUDA objective")
        loss.backward();param=model.coefficients
        if param.device!=device or param.grad.device!=device or not torch.isfinite(param.grad).all():
            raise ValueError("The readout or gradient left the GPU or became nonfinite")
        gradient=float(param.grad.norm());opt.step()
        if any(t.device!=device for t in opt.state[param].values()):raise RuntimeError("Adam state left CUDA")
        row[role]={"loss":float(loss.detach()),"gradient_norm":gradient}
    return {"address":address,"audio":identity,"training_device":str(device),"arms":row}


def fit_or_replay(p,digest,out,base,stage,limit,*,method=method,make_students=students,take_step=step,
                  state_signatures=signatures,track_key="fit",parent_key="peers"):
    options={"recipe":method.RECIPE,"parameters":method.parameters}
    control,candidate=method.RECIPE.arms
    allowed(p);audio.check_runtime(p,digest,out,create=stage=="fit")
    pair=audio.parent_pair(base);device=next(pair.parameters()).device;models,opts=make_students(device)
    initial=checkpoint.state_sha256(pair.state_dict())
    saved=out/"paired.pt";first=out/"step-one.pt";items={r["id"]:r for r in p[track_key]};seen=set()
    source=first if stage=="replay" else saved
    history=[]
    if source.exists():
        history=paired.restore_students(source,models,opts,plan_sha256=digest,target=method.RECIPE.targets[0],parents=p[parent_key],
                base_state_sha256=initial,schedule=p["schedule"],learning_rate=method.LR,runtime_device="cuda",**options)
        print("Restored both GPU readouts at",len(history),flush=True)
    def second():return {"plan_sha256":digest,"update":history[-1],"states":state_signatures(models,opts)}
    if stage=="replay":
        end=read(out/"endpoint.json")
        if len(history)!=1 or sha(first)!=end["step_one_sha256"]:raise ValueError("Missing original first CUDA update")
        history.append(take_step(p,base,pair,models,opts,items,p["schedule"][1],seen))
        payload=second()
        if payload!=read(out/"step-two.json"):raise ValueError("CUDA optimizer replay differs")
        save(out/"recovery-verification.json",dict(plan_sha256=digest,device="cuda",first_sha256=sha(first),second_update_exact=True,states=payload["states"]));return
    if len(history)==1:audio.first_checkpoint(saved,first)
    if len(history)==2:save(out/"step-two.json",second())
    for index,address in enumerate(p["schedule"][len(history):],len(history)+1):
        if index>limit:break
        row=take_step(p,base,pair,models,opts,items,address,seen);history.append(row)
        if index==1 and row["arms"][control]["loss"]!=row["arms"][candidate]["loss"]:raise ValueError("Readouts did not start at the same identity waveform")
        if index<=2 or index%4==0 or index==limit:
            paired.save_step(saved,models,opts,p[parent_key],initial,digest,method.RECIPE.targets[0],method.STEPS,history,**options)
            if index==1:audio.first_checkpoint(saved,first)
            if index==2:save(out/"step-two.json",second())
        print("Paired CUDA update",index,address["guard"],flush=True)
    if len(history)!=method.STEPS:return
    h=sha(saved);arms={}
    for k in method.RECIPE.arms:
        obj=method.deploy(saved,h,k,p[parent_key])
        assert checkpoint.state_sha256(obj.state_dict())==checkpoint.state_sha256(models[k].state_dict())
        arms[k]=obj.specification()
    endpoint=dict(plan_sha256=digest,checkpoint_sha256=h,step_one_sha256=sha(first),device="cuda",steps=method.STEPS,arms=arms,
                  runtime_sha256=sha(out/"fit-identity.json"),original_clips=sum(r["address"]["donor"] is None for r in history))
    if (out/"endpoint.json").exists() and read(out/"endpoint.json")!=endpoint:raise ValueError("Sealed bounded states changed")
    save(out/"endpoint.json",endpoint)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("stage",choices=("fit","replay","score","report"))
    ap.add_argument("--plan",type=Path,required=True);ap.add_argument("--sha256",required=True);ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--stop-after",type=int,default=method.STEPS);ap.add_argument("--panel",choices=("transfer","development","fresh"))
    a=ap.parse_args();p=read(a.plan)
    if (a.sha256!=sha(a.plan) or p["schema"]!=method.RECIPE.schema or p["steps"]!=method.STEPS or p["lr"]!=method.LR or p["fit_device"]!="cuda"
            or any(sha(f)!=h for f,h in (p["source_bindings"]|p["input_bindings"]).items())):raise ValueError("Bounded training protocol or inputs changed")
    if (p["schedule"]!=audio.make_schedule(p["fit"],p["seed"]) or len(p["schedule"])!=method.STEPS
            or len({r["artist"] for k in ("fit","transfer","development","fresh") for r in p[k]})!=sum(len(p[k]) for k in ("fit","transfer","development","fresh"))):
        raise ValueError("Changed addresses or overlapping fit and assessment artists")
    if (a.stage=="score")!=(a.panel is not None) or not 1<=a.stop_after<=method.STEPS or a.stage!="fit" and a.stop_after!=method.STEPS:ap.error("Invalid stage options")
    allowed(p);a.output.mkdir(exist_ok=True,parents=True)
    from . import bounded_readout_evaluation as evaluation
    if a.stage=="report":evaluation.report(p,a.sha256,a.output);return
    device=audio.training_device(p);configure(p["seed"],device);base=systems(p,device)
    if a.stage=="score":evaluation.collect(p,a.sha256,a.output,base,a.panel);return
    with record_lock(a.output/"fit.lock"):fit_or_replay(p,a.sha256,a.output,base,a.stage,a.stop_after)


if __name__=="__main__":main()
