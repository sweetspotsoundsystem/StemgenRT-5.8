"""Train the native residual vocal specialist on a singer paired with different accompaniments."""
from collections import defaultdict
from functools import partial
import os
import random
import sys
from types import SimpleNamespace

import torch

from . import bass_mask_pilot as paired, checkpoint, fader_null, fader_training, parallel_residual_vocals as early
from . import parallel_vocal_regret as trained, residual_vocal, source_consistency, task_trained_drums as physical
from . import vocal_correction_shrinkage as shrink
from .joint_residual_training import check_track,read_audio
from .peer_readout_training import allowed

RECIPE=paired.PairedHeadRecipe("accompaniment-invariant-vocals-v1",("remix_supervision","accompaniment_invariance"),("cross_artist_remix",))
STEPS,LR=1024,2e-5
CONSISTENCY=.25
ORIGIN="accompaniment_invariant_vocals"


def pair_schedule(original,seed):
    """Permute backgrounds once per corpus while keeping every singer and partner artist distinct."""
    fields=("id","name","artist","root","offset")
    keys=[(a["id"],a["offset"]) for a in original]
    if len(set(keys))!=len(keys):raise ValueError("Each physical training crop must be unique")
    decks=defaultdict(lambda:defaultdict(list))
    for i,a in enumerate(original):
        decks[a["root"]][a["artist"]].append(i)
    if len(decks)!=2:raise ValueError("The paired-remix recipe requires two training corpora")
    rng=random.Random(seed);mates={}
    for root in sorted(decks):
        artists=sorted(decks[root]);rng.shuffle(artists)
        indices=[]
        for singer in artists:
            clips=list(decks[root][singer]);rng.shuffle(clips);indices.extend(clips)
        count=len(indices);largest=max(len(v) for v in decks[root].values())
        if 2*largest>count:raise ValueError("Insufficient distinct artists for a complete derangement")
        # Shuffle physical excerpts around a cycle so one singer hears many different artists.
        # A block rotation supplies a deterministic fallback for nearly single-artist corpora.
        shift=rng.randint(largest,count-largest)
        for _ in range(32):
            remaining=indices.copy()
            rng.shuffle(remaining)
            cycle=[remaining.pop()]
            while remaining:
                permitted=[i for i,v in enumerate(remaining)
                           if original[v]["artist"]!=original[cycle[-1]]["artist"]
                           and (len(remaining)>1 or original[v]["artist"]!=original[cycle[0]]["artist"])]
                if not permitted:break
                cycle.append(remaining.pop(rng.choice(permitted)))
            if not remaining:
                indices,shift=cycle,1
                break
        for i,at in enumerate(indices):
            partner=original[indices[(i+shift)%count]]
            if partner["artist"]==original[at]["artist"]:raise ArithmeticError("Artist matched its own accompaniment")
            mates[at]={k:partner[k] for k in fields}
    return [{k:v[k] for k in fields}|dict(guard=v["guard"],partner=mates[i]) for i,v in enumerate(original)]


def views(singer,backing,guard,warm,*,natural=False,max_output_scale=None):
    if guard not in ("vocal_solo","vocal_absent") or not 0<warm<singer["mixture"].shape[-1]:
        raise ValueError("Require a registered intervention and a positive warmup")
    a,va,oa=(singer[k] for k in ("mixture","vocals","other"))
    b,vb,ob=(backing[k] for k in ("mixture","vocals","other"))
    if a.ndim!=2 or a.shape[0]!=2 or any(x.shape!=a.shape or x.dtype!=torch.float32 or x.device!=a.device for x in (a,va,oa,b,vb,ob)):
        raise ValueError("Both artists must supply the same physical stereo crop format")
    bg_a,bg_b=a-va,b-vb
    rms=lambda x:x[...,:warm].double().square().mean().sqrt()
    scale=(rms(bg_a)/rms(bg_b).clamp_min(1e-12)).clamp(.5,2.).float()
    solo=guard=="vocal_solo"
    if natural:scale=scale.new_ones(())
    mix=torch.stack((a,a if natural else va+scale*bg_b,va if solo else bg_a))
    limiter=(.95/mix.abs().amax().clamp_min(1e-12)).clamp_max(1.)
    if max_output_scale is not None:
        limiter=torch.minimum(limiter,max_output_scale)
    targets=torch.stack((va,va,va if solo else torch.zeros_like(va)))
    other=torch.stack((oa,oa if natural else scale*ob,torch.zeros_like(oa) if solo else oa))
    return limiter*mix,limiter*targets,limiter*other,scale,limiter


def parameters(peers):
    child=peers["vocals"]
    if tuple(peers)!=fader_null.SOURCES[:3] or child.sources!=("vocals",):
        raise ValueError("Expected the original three native specialists")
    last=child.backbone.layers-1
    prefixes=tuple("vocals.backbone."+s for s in ("mask_heads.",f"local.{last}.",f"global_memory.{last}."))
    tensors={k:v for k,v in peers.named_parameters() if k.startswith(prefixes)}
    if last<0 or not all(any(k.startswith(s) for k in tensors) for s in prefixes):
        raise ValueError("Missing the final vocal recurrent layer or mask decoder")
    return tensors


def losses(mix,instruments,candidate,incumbent,voice,other,window=4096):
    if (mix.ndim!=3 or mix.shape[0:2]!=(3,2) or window<1 or mix.shape[-1]%window
            or any(w.shape!=mix.shape for w in (instruments,candidate,incumbent,voice,other))):
        raise ValueError("Require three aligned stereo views with complete objective windows")
    def power(x):
        return x.double().reshape(*x.shape[:-1],-1,window).square().mean((-3,-1))
    floor=(.001*power(mix)).clamp_min(1e-10)
    def ratios(v):
        return torch.stack((power(v-voice)+floor,power((mix-(instruments+v))-other)+floor),1)
    change=(ratios(candidate)/ratios(incumbent)).log().mean((1,2))
    weights=change.new_tensor([.35,.35,.30])
    ordinary=weights.dot(change)
    same_floor=(floor[0]+floor[1])*.5
    delta=((power(candidate[0]-candidate[1])+same_floor)/(power(incumbent[0]-incumbent[1])+same_floor)).log().mean()
    return ordinary,delta


def step(p,tracks,base,students,opts,address,seen,*,incumbent,natural=False,supervised_only=False,source_sha=None,gradient_filter=None,audio_loader=None,supervised_objective=None,prepared_views=None,prepare_objectives=None):
    allowed(p);device=next(base.parameters()).device
    if (device.type!="cuda" or p["fit_device"]!="cuda" or torch.cuda.device_count()!=1
            or os.environ.get("CUDA_VISIBLE_DEVICES")!=p["gpu_uuid"]):
        raise RuntimeError("Accompaniment training requires the registered GPU")
    def load(a):
        if audio_loader is None:
            track=tracks[a["id"]];check_track(track,a)
            source=read_audio(track,a["offset"],p|{"scored_samples":p["train_scored_samples"]},seen)
        else:
            source=audio_loader(a)
        return {k:source[k].to(device) for k in ("mixture","vocals","other")}
    partner=address["partner"]
    if address["artist"]==partner["artist"] or address["root"]!=partner["root"]:
        raise ValueError("The two training excerpts must have distinct artists in the same corpus")
    block = p.get("vocal_stream_block_samples")
    stream_options = {} if block is None else {"block": block}
    warm=p["warmup_samples"]
    if prepared_views is None:
        singer=load(address)
        backing=singer if natural else load(partner)
        prepared_views=views(singer,backing,address["guard"],warm,natural=natural)
    waves,voices,others,scale,limit=prepared_views
    with torch.no_grad():
        cpu=waves.cpu();d,b0,b,v,_=residual_vocal.base_signals(base,cpu,device,p["teacher_gain"],**stream_options)
        inputs=(cpu-((d+b0)+v)).to(device)
        m,db,v0,target,bg=(w[...,warm:].to(device) for w in (waves,d+b,v,voices,others))
        fraction,_=shrink.activity(waves,v.to(device),torch.zeros((3,2,15),device=device,dtype=torch.float64))
        fraction=fraction[:,warm//128:];knots=torch.full((3,),.75,device=device,dtype=torch.float64)
        frozen=source_consistency.render_bass(incumbent,inputs,warm,**stream_options)
        baseline=early.correction(m,v0,frozen,fraction,knots,refine_roundoff=p.get("refine_vocal_roundoff",False))
        if prepare_objectives is not None:
            if not supervised_only or supervised_objective is not None:
                raise ValueError("Prepared objectives require an exclusive supervised fit")
            objectives = prepare_objectives(m,db,v0,inputs,warm,fraction,knots,baseline,target,bg)
            if set(objectives) != set(students):
                raise ValueError("A student is missing its prepared target")

    rows={}
    for arm,student in students.items():
        opt=opts[arm];opt.zero_grad(set_to_none=True);child=student["vocals"]
        # The reference is the exact playback forward. The dropout-free training GRUs reserve backward state.
        with torch.no_grad():emitted=source_consistency.render_bass(child,inputs,warm,**stream_options)
        with physical.input_gradient(child):
            differentiable=source_consistency.render_bass(child,inputs,warm,**stream_options)
            extra=emitted+(differentiable-differentiable.detach())
            y=trained.deployed_vocal(m,v0,extra,fraction,knots,refine_roundoff=p.get("refine_vocal_roundoff",False))
            ordinary,delta=losses(m,db,y,baseline,target,bg)
            loss=ordinary if supervised_only or arm==RECIPE.arms[0] else (1.-CONSISTENCY)*ordinary+CONSISTENCY*delta
            objective = supervised_objective if prepare_objectives is None else objectives[arm]
            if objective is not None:
                if not supervised_only:
                    raise ValueError("Custom waveform supervision requires a supervised-only fit")
                loss,statistics=objective(m,db,y,baseline,target,bg,ordinary)
            if loss.device!=device or not torch.isfinite(loss):raise ArithmeticError("Invalid CUDA accompaniment loss")
            loss.backward()
        named=parameters(student);params=tuple(named.values())
        if any(v.device!=device or v.grad is None or v.grad.device!=device for v in params):
            raise RuntimeError("A vocal recurrent or mask gradient left CUDA")
        if gradient_filter is not None:
            gradient_filter(arm,named)
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step()
        if any(z.device!=device for slot in opt.state.values() for z in slot.values()):raise RuntimeError("Adam moments left CUDA")
        with torch.no_grad():
            upper=early.bounds.bound_ratios(m,v0,y).amax(0).tolist()
        rows[arm]=dict(supervised=ordinary.item(),null=delta.item(),loss=loss.item(),gradient_norm=norm.item(),worst_vocal_ratios=upper,
                       incumbent_peak_difference=float((y.detach()-baseline).abs().max()))
        if objective is not None:
            rows[arm]["target_statistics"]=statistics
    return dict(address=address,training_device=str(device),source_checkpoint_sha256=source_sha or p["projected_reference"]["checkpoint_sha256"],
                audio_sha256=checkpoint.state_sha256({"mix":waves,"vocals":voices,"other":others}),
                incumbent_sha256=checkpoint.state_sha256({"early_input":inputs,"incumbent_vocal":baseline}),
                accompaniment_scale=scale.item(),common_output_scale=limit.item(),arms=rows)


previous=partial(trained.previous,schema=RECIPE.schema)
deploy=partial(trained.deploy,method=sys.modules[__name__])
assess=partial(trained.assess,method=sys.modules[__name__])
report=partial(trained.report,recipe=RECIPE,matched_improvement=.001)
streaming_session=partial(trained.streaming_session,method=sys.modules[__name__])


def train(p,digest,out,children,*,replay):
    peers=fader_null.peer_models(children);incumbent=shrink.source(previous(p),peers)
    names=parameters(peers)
    initial={"vocals."+k:v.detach() for k,v in incumbent.named_parameters() if "vocals."+k in names}
    if tuple(initial)!=tuple(names):raise ValueError("The trained donor has different recurrent and mask tensors")
    protocol=SimpleNamespace(RECIPE=RECIPE,LR=LR,STEPS=STEPS,parameters=parameters,
                             step=partial(step,incumbent=incumbent),deploy=partial(deploy,p|{"active_digest":digest}))
    fader_training.fit(p,digest,out,children,STEPS,replay=replay,protocol=protocol,initial_heads=initial)


if __name__=="__main__":trained.main(sys.modules[__name__])
