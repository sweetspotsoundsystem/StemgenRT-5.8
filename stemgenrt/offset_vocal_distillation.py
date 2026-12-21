"""Distill an offline sample-origin vocal ensemble into the existing native fifth call."""
from functools import partial
import math
import sys
from types import SimpleNamespace

import torch

from . import accompaniment_invariant_vocals as remix, bass_mask_pilot as paired, checkpoint
from . import commercial_remix_domain_training as domain, continued_accompaniment_vocals as continued
from . import fader_null, fader_training, frequency_vocal_distillation as design
from . import harmonic_backing_exchange as backing, parallel_residual_vocals as early, parallel_vocal_regret as runner
from . import rate_shift_ensemble, shrinkage_catalogues as catalogue, stereo_wiener_training as scoring
from . import vocal_consensus_distillation as training, vocal_consensus_oracle as teachers
from .peer_readout_training import allowed,read,save,sha


RECIPE=paired.PairedHeadRecipe("offset-vocal-distillation-v1",("native_grid_teacher","offset_mean_teacher"),("offset_vocal_teacher",))
STEPS,LR=512,1e-5
SCORE_PANELS=design.SCORE_PANELS
ORIGIN="offset_vocal_distillation"
INCUMBENT,ALTERNATE=continued.INCUMBENT,training.ALTERNATE
parameters=remix.parameters


def previous(plan):
    source=continued.previous(plan,schema=RECIPE.schema)
    teacher=plan["offset_teacher"]
    if any(sha(teacher[k])!=teacher[k+"_sha256"] for k in ("plan","result","native")):
        raise ValueError("Changed the registered offline teacher")
    result=read(teacher["result"]);native=read(teacher["native"]);rule=plan["objective"]
    if (result["plan_sha256"]!=teacher["plan_sha256"] or native["plan_sha256"]!=teacher["plan_sha256"]
            or native["samples_outside_tolerance"] or result["selected"]!="offset"
            or plan["schedule"]!=design.schedule(plan["decks"],plan["seed"])
            or plan["vocal_stream_block_samples"]!=32768 or not plan["refine_vocal_roundoff"]
            or rule["distillation_weight"]!=.75 or rule["physical_weight"]!=.25
            or rule["offset_samples"]!=list(rate_shift_ensemble.OFFSETS) or rule["ensemble_weights"]!=[.5,.25,.25]):
        raise ValueError("Changed sample-origin teacher, fitted objective or schedule")
    table=result["panels"]
    if (min(table[k]["vocals"]["mean"] for k in ("studio","commercial"))<.020 or table["external"]["vocals"]["mean"]<-.010):
        raise ValueError("The observed whole-song vocal teacher did not qualify")
    return source


def denominator(mix, original, offset):
    if mix.ndim!=3 or mix.shape[:2]!=(3,2) or mix.shape!=original.shape or offset.shape!=mix.shape:
        raise ValueError("Expected three aligned stereo teacher views")
    difference=(offset.double()-original.double()).square().sum((1,2))
    floor=.001*mix.double().square().sum((1,2))
    return torch.maximum(difference,floor).clamp_min(1e-12*mix[0].numel())


def objectives(bank, weight, statistics):
    def loss(arm,mixture,instruments,y,incumbent,truth,other,ordinary):
        imitation=training.distillation_loss(y,bank[arm],weight)
        return .25*ordinary+.75*imitation,statistics|{"distillation_loss":imitation.detach().item()}
    return {a:partial(loss,a) for a in RECIPE.arms}


@torch.no_grad()
def targets(waves, voices, others, warmup, render):
    """Derive both targets from the same original physical audio, before scoring."""
    device=waves.device
    if device.type!="cuda":raise RuntimeError("Registered acoustic teachers require CUDA")
    rows={a:[] for a in RECIPE.arms};physical={}
    for i,(mixture,voice,other) in enumerate(zip(waves,voices,others,strict=True)):
        final=rate_shift_ensemble.offline_views(mixture.cpu().numpy(),render,("offset",))
        ordinary=torch.from_numpy(final["original"][...,warmup:]).to(device)
        both=torch.from_numpy(final["offset"][...,warmup:]).to(device)
        original=ordinary[2];offset=both[2];w=mixture[...,warmup:];v=voice[...,warmup:];o=other[...,warmup:]
        rows[RECIPE.arms[0]].append(original);rows[RECIPE.arms[1]].append(offset)
        def energies(guess):
            residual=w-((ordinary[0]+ordinary[1])+guess)
            return [(guess.double()-v).square().sum().item(),(residual.double()-o).square().sum().item()]
        physical[("natural","remix","guard")[i]]=dict(native=energies(original),offset_vocals_only=energies(offset),
            signal=[v.double().square().sum().item(),o.double().square().sum().item()])
    bank={a:torch.stack(stems) for a,stems in rows.items()}
    a,b=(bank[key] for key in RECIPE.arms)
    d=denominator(waves[...,warmup:],a,b)
    facts=dict(teacher_sha256=checkpoint.state_sha256(bank),native_sha256=checkpoint.state_sha256({"vocals":a}),
               offset_sha256=checkpoint.state_sha256({"vocals":b}),denominators=d.tolist(),
               displacement=(b.double()-a.double()).square().sum((1,2)).tolist(),reference_metrics=physical,
               scored_frames=a.shape[-1],passes_per_view=3)
    return bank,d,facts


def train(plan,digest,out,children,*,replay):
    previous(plan);peers=fader_null.peer_models(children);device=next(peers.parameters()).device
    all_teachers,knots=teachers.sources(plan,peers,device);schedule,inc=all_teachers["joint"]
    loader=domain.CommercialCrops(plan|{"schedule":[{"commercial":c if c["root"]=="commercial_training" else None} for c in plan["schedule"]]})
    def render(w):
        return early.render(peers,torch.from_numpy(w)[None],device,plan["teacher_gain"],inc,knots,schedule,refine_roundoff=True,block=32768)[0].numpy()
    def update(p,tracks,base,students,optimizers,address,seen):
        allowed(p)
        singer,back=[backing.media(p,tracks,c,seen,loader) for c in (address,address["partner"])]
        views=remix.views(singer,back,address["guard"],p["warmup_samples"])
        bank,weights,stats=targets(*views[:3],p["warmup_samples"],render)
        def prepared(*_):
            return objectives(bank,weights,stats)
        return remix.step(p,tracks,base,students,optimizers,address,seen,incumbent=inc,supervised_only=True,
                          source_sha=p["continued_source"]["checkpoint_sha256"],prepared_views=views,prepare_objectives=prepared)
    names=parameters(peers)
    initial={"vocals."+k:v.detach() for k,v in inc.named_parameters() if "vocals."+k in names}
    if tuple(initial)!=tuple(names):raise ValueError("Incomplete native vocal family")
    protocol=SimpleNamespace(RECIPE=RECIPE,STEPS=STEPS,LR=LR,parameters=parameters,step=update,
                             deploy=partial(deploy,plan|{"active_digest":digest}))
    fader_training.fit(plan,digest,out,children,STEPS,replay=replay,protocol=protocol,initial_heads=initial)


module=sys.modules[__name__]
deploy=partial(continued.deploy,method=module)
streaming_session=partial(continued.streaming_session,method=module)
assess=partial(domain.assess,method=module,catalogue_labels=("commercial","reference_level"))
donors=partial(training.donors,method=module)


def report(plan,digest,out):
    history=torch.load(out/"paired.pt",map_location="cpu",weights_only=True)["history"]
    if len(history)!=STEPS or [r["address"] for r in history]!=plan["schedule"]:raise ValueError("Incomplete student steps")
    movement=[0.,0.,0.]
    for row in history:
        common=[]
        for k in RECIPE.arms:
            arm=row["arms"][k]
            info=dict(arm["target_statistics"])
            imitation=info.pop("distillation_loss")
            if not math.isclose(arm["loss"],.25*arm["supervised"]+.75*imitation,rel_tol=2e-12,abs_tol=2e-12):
                raise ValueError("The recorded paired objective does not match its physical components")
            common.append(info)
        a,b=common
        if (row["training_device"]!="cuda:0" or a!=b or a["passes_per_view"]!=3 or a["scored_frames"]!=65536
                or any(v<0 for v in a["displacement"]) or any(d<=0 for d in a["denominators"])):
            raise ValueError("Changed paired waveform targets")
        movement=[u+v for u,v in zip(movement,a["displacement"],strict=True)]
    arms=("parallel",INCUMBENT,ALTERNATE,*RECIPE.arms)
    pairs=[(a,b) for a in arms for b in ("teacher","parent")]+[(a,b) for i,a in enumerate(arms) for b in arms[:i]]+[("teacher","parent")]
    panels,files,coverage,cert=scoring.summarize_results(plan,digest,out,arms,pairs)
    extra,counts,more,tails=catalogue.summarize(plan,digest,out,arms,pairs,labels=("commercial","reference_level"))
    panels.update(extra);criteria=training.decisions(panels,arms=RECIPE.arms);passed=all(criteria.values())
    save(out/"result.json",dict(plan_sha256=digest,endpoint_sha256=sha(out/"endpoint.json"),panels=panels,files=files|more,
         coverage=coverage|counts,certificates=cert,vocal_tails=tails,training_device="cuda:0",teacher_displacement=movement,
         teacher_views=3*STEPS,criteria={RECIPE.arms[1]:criteria},qualified_arms={RECIPE.arms[1]:passed},qualifies=passed))


if __name__=="__main__":runner.main(module)
