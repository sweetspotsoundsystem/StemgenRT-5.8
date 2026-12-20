"""Learn the usefulness and sign of existing spectral corrections with matched GPU fits."""
import torch
from torch.nn import functional as F
from . import bass_vocal_coupling as waves, bass_vocal_training as audio, spectral_confidence as method, spectral_readout
from .context_readout_training import run_study
from .peer_readout_training import allowed
from .spectral_readout_training import sampled_hops, parent_audio

HOPS = 128
PURPOSE = "confidence-hops"


def frozen_gain(plan, device):
    ref = plan["spectral_gain"]
    if plan["confidence_parents"] != {**plan["peers"],"spectral_gain":ref["sha256"]}:
        raise ValueError("Confidence input models changed")
    return spectral_readout.deploy(ref["path"],ref["sha256"],"gain",plan["peers"]).to(device)


def students(device):
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("Confidence fitting requires CUDA")
    heads={a:method.SpectralConfidence(a,device=device) for a in method.RECIPE.arms}
    heads["signed"].load_state_dict(heads["positive"].state_dict())
    return heads,{a:torch.optim.Adam(h.parameters(),lr=method.LR,foreach=False,capturable=True) for a,h in heads.items()}


def weighted_sign_loss(margins,base,fitted,truth):
    delta=(fitted-base).unflatten(-1,(-1,128))
    err=(truth-base).unflatten(-1,(-1,128))
    # Weight a sign error by its physical contribution to squared source error.
    projection=(delta*err).sum((2,4))
    weight=projection.abs()
    weight=weight.minimum(8*weight.mean(-1,keepdim=True))
    totals=weight.sum(-1).clamp_min(1e-12)
    loss=F.softplus(-projection.sign()*margins.permute(0,2,1))
    per_view=((weight*loss).sum(-1)/totals).mean(1)
    return (per_view*per_view.new_tensor([.7,.2,.1])).sum()


def step(plan,parents,pair,heads,opts,items,address,seen):
    allowed(plan)
    device=next(pair.parameters()).device
    if device.type!="cuda" or plan["fit_device"]!="cuda":
        raise ValueError("Confidence optimizer updates require the registered GPU")
    wave,bt,vt,ot,identity=audio.materialize(plan,parents,items,address,seen)
    w=plan["warmup_samples"]
    hops=sampled_hops(address,plan["scored_samples"]//128,plan["seed"],count=HOPS,purpose=PURPOSE)
    indices=torch.tensor(hops,device=device)
    with torch.no_grad():
        phys,global_memory=parent_audio(parents,wave.to(device),w,return_memory=True)
        memory=global_memory.index_select(1,indices)
        frames=phys.unfold(-1,1024,128).index_select(-2,indices)
        mix,drums,bass,vocals=frames[...,-128:].flatten(-2).unbind(1)
        fitted=parents[-1].correct_frames(frames).flatten(-2)
        fb,fv=fitted.unbind(1)
        features=heads["positive"].features(mix,drums,bass,vocals,fb,fv,memory)
        def pick(x):
            return x[...,w:].to(device).unflatten(-1,(-1,128)).index_select(-2,indices).flatten(-2)
        targets=[pick(t) for t in (bt,vt,ot)]
        truth=torch.stack(targets[:2],dim=1)
        base=torch.stack((bass,vocals),dim=1)
    metrics={}
    for arm,head in heads.items():
        opt=opts[arm];opt.zero_grad(set_to_none=True)
        factors,margins=head.scale(features)
        b,v=head.apply_factor(bass,vocals,fb,fv,factors)
        waveform,_=waves.components(b,v,bass,vocals,drums[:2],mix,*targets,"coupled")
        direction=weighted_sign_loss(margins,base,fitted,truth)
        loss=.6*direction+3.2*(waveform-1.)
        if loss.device!=device or not torch.isfinite(loss):
            raise ArithmeticError("Nonfinite confidence loss on the registered GPU")
        loss.backward()
        if any(t.grad is None or t.grad.device!=device or t.device!=device for t in head.parameters()):
            raise RuntimeError("Confidence parameters or gradients left CUDA")
        gradient=torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if any(t.device!=device for slot in opt.state.values() for t in slot.values()):
            raise RuntimeError("Confidence Adam state left CUDA")
        metrics[arm]=dict(loss=float(loss.detach()),sign_loss=float(direction.detach()),waveform_loss=float(waveform.detach()),
                          gradient_norm=float(gradient),negative_fraction=float((factors<0).float().mean()))
    return dict(address=address,audio=identity,spectral_hops=hops,training_device=str(device),arms=metrics)


def main():
    from . import spectral_confidence_evaluation as evaluation
    run_study(method,students,step,evaluation,__doc__,extra_model=frozen_gain,parent_key="confidence_parents")


if __name__=="__main__":
    main()
