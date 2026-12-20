"""Train the bounded native Vocals caller with a vocal-first parameter update."""
from functools import partial
import sys

import torch

from . import bass_mask_pilot as paired, projected_vocal_expert as prior
from . import residual_vocal_expert as expert, source_consistency
from .peer_readout_training import read, save, sha
from .vocal_projection_gradient import NearestVocal

RECIPE = paired.PairedHeadRecipe("vocal-priority-training-v1", ("vocal_only","vocal_tangent"), ("bounded_missing_vocals",))
PREVIOUS = "previous_projected"
CONTROL = prior.CONTROL
STEPS, LR = prior.STEPS, prior.LR
parameters, render, strength = prior.parameters, prior.render, prior.strength
deploy = partial(expert.deploy, recipe=RECIPE, origin_key="vocal_priority")
load_donor = partial(expert.load_donor, recipe=RECIPE, origin_key="vocal_priority")


def previous_donors(p, peers):
    ref = p["projected_reference"]
    if sha(ref["plan"]) != ref["plan_sha256"]:
        raise ValueError("Changed previous projected vocal study")
    old = read(ref["plan"])
    if old["bounded_control"] != p["bounded_control"] or old["peers"] != p["peers"]:
        raise ValueError("Previous vocal expert uses different frozen parents")
    donor = prior.load_donor(old,ref["plan_sha256"],peers,ref["checkpoint"],ref["checkpoint_sha256"],"projected_objective")
    return {PREVIOUS:donor}


def tangent_step(vocal, other, adam_displacement):
    """Compute the additional descent vector in double precision with fixed vocal slope."""
    if vocal.shape != other.shape or other.shape != adam_displacement.shape or vocal.dtype != torch.float64:
        raise ValueError("Expected matching double-precision parameter vectors")
    v2, o2 = torch.dot(vocal,vocal), torch.dot(other,other)
    safe_v2 = torch.where(v2>0, v2, 1.)
    safe_o = torch.where(o2>0, o2.sqrt(), 1.)
    tangent = other - (torch.dot(vocal,other)/safe_v2)*vocal
    budget = .5 * torch.linalg.vector_norm(adam_displacement)
    return torch.where((v2>0) & (o2>0), -(budget/safe_o)*tangent, 0.)


def step(p, tracks, base, students, optimizers, address, seen):
    device, donor, scored, audio_hash, anchor_hash = prior.training_inputs(p, tracks, base, address, seen)
    mix, _, anchor = scored[:3]
    reports = {}
    for arm,student in students.items():
        opt = optimizers[arm]
        opt.zero_grad(set_to_none=True)
        extra = source_consistency.render_bass(student["vocals"], donor, p["warmup_samples"])
        predicted = NearestVocal.apply(mix, anchor, anchor + p["correction_gain"]*extra)
        vloss, oloss = prior.objective(*scored, predicted)
        if vloss.device != device or not torch.stack((vloss,oloss)).isfinite().all():
            raise ArithmeticError("Invalid projected training objective")
        params = tuple(parameters(student).values())
        vg = torch.autograd.grad(vloss, params, retain_graph=True)
        og = torch.autograd.grad(oloss, params)
        def vector(tensors):
            return torch.cat([x.detach().reshape(-1) for x in tensors]).double()
        v, o = vector(vg), vector(og)
        if not (v.isfinite().all() and o.isfinite().all()) or any(w.device!=device for w in (*params,*vg,*og)):
            raise ArithmeticError("Both native parameter gradients must be finite and on CUDA")
        before = vector(params)
        for param, grad in zip(params,vg,strict=True):
            param.grad = grad
        norm = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        if any(t.device!=device for state in opt.state.values() for t in state.values()):
            raise RuntimeError("Native vocal Adam moments left CUDA")
        after_adam = vector(params)
        displacement = after_adam - before
        addition = tangent_step(v,o,displacement) if arm=="vocal_tangent" else torch.zeros_like(displacement)
        if arm=="vocal_tangent":
            with torch.no_grad():
                for param,delta in zip(params,addition.split([w.numel() for w in params]),strict=True):
                    param.copy_((param.double()+delta.view_as(param)).to(param.dtype))
        actual = vector(params)-after_adam
        with torch.no_grad():
            vmax,omax,step_norm,aux_norm = (torch.linalg.vector_norm(z) for z in (v,o,displacement,addition))
            vocal_slope,other_slope = torch.dot(v,addition),torch.dot(o,addition)
            # Explicit double-precision error bounds for the computed tangent and step budget.
            if ((vocal_slope.abs() > 1e-10*vmax*step_norm + 1e-26) or
                    (other_slope > 1e-10*omax*step_norm + 1e-26) or
                    (aux_norm > .5000000001*step_norm + 1e-26)):
                raise ArithmeticError("The supplementary step violated the vocal tangent or trust radius")
            maxima = prior.bounds.bound_ratios(mix,anchor,predicted).amax(0).tolist()
            reports[arm] = dict(supervised=vloss.item(), null=oloss.item(), loss=vloss.item(), gradient_norm=norm.item(),
                                vocal_norm=vmax.item(), other_norm=omax.item(), adam_norm=step_norm.item(),
                                auxiliary_norm=aux_norm.item(), rounded_auxiliary_norm=actual.norm().item(),
                                adam_vocal_slope=torch.dot(v,displacement).item(), adam_other_slope=torch.dot(o,displacement).item(),
                                extra_vocal_slope=vocal_slope.item(), extra_other_slope=other_slope.item(),
                                rounded_vocal_slope=torch.dot(v,actual).item(), rounded_other_slope=torch.dot(o,actual).item(),
                                rounding_norm=(actual-addition).norm().item(), gradient_dot=torch.dot(v,o).item(), worst_vocal_ratios=maxima)
    return dict(address=address, training_device=str(device), audio_sha256=audio_hash, base_waveforms_sha256=anchor_hash, arms=reports)


class VocalPrioritySession(prior.ProjectedExpertSession):
    origin_key = "vocal_priority"
    arms = RECIPE.arms


def assess(p,digest,out,children,label):
    prior.assess(p,digest,out,children,label,recipe=RECIPE,loader=load_donor,controls=previous_donors)


def criteria(tab, dev, frozen, previous):
    def ge(key, minimum):
        return tab[key]["mean"] is not None and tab[key]["mean"]>=minimum
    advanced = previous["vocals"]
    return dict(vocals=ge("vocals",.030) and tab["vocals"]["ci975"][0]>0, other=ge("other",.040), four=ge("four_stems",.018),
                previous_vocals=advanced["mean"] is not None and advanced["mean"]>=.012 and advanced["ci95"][0]>0,
                previous_four=previous["four_stems"]["mean"] is not None and previous["four_stems"]["mean"]>=0,
                frozen_vocals=frozen is not None and frozen>=.010, development=dev is not None and dev>=0,
                interventions=all(ge(k,-.05) for k in prior.study.KINDS[1:]), drums_bass_exact=all(tab[k]["mean"]==0 for k in ("drums","bass")),
                per_hop_bounds=True)


def report(p,digest,out):
    ep=out/"endpoint.json";end=read(ep)
    if end["plan_sha256"]!=digest or sha(out/"paired.pt")!=end["checkpoint_sha256"] or end["steps"]!=STEPS:
        raise ValueError("Changed vocal-priority endpoint")
    arms=(*RECIPE.arms,CONTROL,PREVIOUS)
    pairs=[(a,b) for a in arms for b in ("parent","teacher")]
    pairs.extend((a,b) for a in RECIPE.arms for b in (CONTROL,PREVIOUS))
    pairs.extend([("vocal_tangent","vocal_only"),(PREVIOUS,CONTROL),("teacher","parent")])
    panels,files,coverage,cert=prior.study.summarize_results(p,digest,out,arms,pairs)
    tests={}
    for arm in RECIPE.arms:
        dev=panels["development"][arm+"_vs_teacher"]["vocals"]["mean"]
        transfer=panels["transfer"]
        tests[arm]=criteria(transfer[arm+"_vs_teacher"],dev,transfer[arm+"_vs_"+CONTROL]["vocals"]["mean"],transfer[arm+"_vs_"+PREVIOUS])
    passed={a:all(v.values()) for a,v in tests.items()}
    save(out/"result.json",dict(plan_sha256=digest,endpoint_sha256=sha(ep),fit_device="cuda:0",files=files,panels=panels,
                               coverage=coverage,certificates=cert,criteria=tests,qualified_arms=passed,qualifies=any(passed.values())))
    print("Held vocal-priority comparison",passed,flush=True)


if __name__=="__main__":
    prior.main(protocol=sys.modules[__name__])
