"""Measure how much of the offline vocal target survives the existing native projection."""
from collections import defaultdict
import math

import numpy as np
import torch

from . import bounded_residual_vocals as bounds, checkpoint, parallel_residual_vocals as native
from . import rate_shift_ensemble as ensemble, rate_shift_screen as pilot
from . import vocal_consensus_oracle as clips, vocal_correction_shrinkage as shrink

SCHEMA = "native-vocal-reachable-target-v1"
SEED = 20261413
GAIN = .7
SHRINK = .75
METRICS = ("retained", "vocals", "other", "vocal_solo", "vocal_absent")
ROLES = pilot.ROLES


@torch.no_grad()
def inverse_target(mix, parent, target):
    """Pass an ideal unconstrained raw expert through the released FP32 output rules."""
    if (mix.ndim != 3 or mix.shape[1] != 2 or mix.shape[-1] < 1 or parent.shape != mix.shape
            or target.shape != mix.shape or any(v.device != mix.device or v.dtype != torch.float32 for v in (mix,parent,target))):
        raise ValueError("Expected aligned, nonempty stereo float32 waves")
    raw = (target - parent) / (GAIN * SHRINK)
    knots = torch.full((3,),SHRINK,device=mix.device,dtype=torch.float64)
    history = None
    out = torch.empty_like(parent)
    for left in range(0,mix.shape[-1],32768):
        sl = slice(left,left+32768)
        m,v,x = (t[...,sl] for t in (mix,parent,raw))
        fraction,history = shrink.activity(m,v,history)
        out[...,sl] = native.correction(m,v,x,fraction,knots,refine_roundoff=True)
    return out, raw


def gpu_renderer(plan, peers, donors, knots, device):
    if torch.device(device).type != "cuda" or knots.tolist() != [SHRINK]*3:
        raise ValueError("The acoustic target requires the registered CUDA model")
    def render(x):
        mix = torch.from_numpy(x)[None]
        leaves, vocals, _ = native.scheduled_signals(peers,mix,device,plan["teacher_gain"],knots,{"joint":donors["joint"]},
                                                     refine_roundoff=True,block=32768)
        drums,_,bass,parent,_ = leaves
        voice = vocals["joint"]
        return torch.stack((drums,bass,voice,mix-((drums+bass)+voice)),1)[0].numpy(), parent[0].numpy()
    return render


def waveforms(wave, render, device):
    anchor = []
    def voice_and_stems(x):
        stems, parent = render(x)
        if not anchor:
            if parent.dtype != np.float32 or parent.shape != wave.shape:
                raise ValueError("The first-stage vocal reference is not sample aligned")
            anchor.append(parent)
        return stems
    outputs = ensemble.offline_views(wave,voice_and_stems,("offset",))
    original = outputs["original"]
    m = torch.from_numpy(wave)[None].to(device)
    parent = torch.from_numpy(anchor[0])[None].to(device)
    target = torch.from_numpy(outputs["offset"][2])[None].to(device)
    limited,raw = inverse_target(m,parent,target)
    rendered = {"original":original}
    for key,v in (("offline_vocal",target),("reachable",limited)):
        v = v[0].cpu().numpy()
        d,b = original[:2]
        rendered[key] = np.stack((d,b,v,wave-((d+b)+v)))
    ratios = bounds.bound_ratios(m,parent,limited).tolist()
    facts = dict(parent_sha256=checkpoint.state_sha256({"vocals":parent}),raw_target_sha256=checkpoint.state_sha256({"correction":raw}),
                 worst_vocal_ratios=ratios)
    return rendered,facts


@torch.inference_mode()
def measure(plan, media, peers, donors, knots, device):
    rule = plan["objective"]
    if ((rule["seed"],rule["native_gain"],rule["shrinkage"],rule["bound_db"],rule["teacher_weights"],rule["offset_samples"],
         rule["score_start"],rule["tail_samples"],rule["floor_power_ratio"]) !=
        (SEED,GAIN,SHRINK,bounds.BOUND_DB,[.5,.25,.25],list(ensemble.OFFSETS),pilot.SCORE_START,pilot.TAIL,1e-8)
            or not plan["refine_vocal_roundoff"] or plan["vocal_stream_block_samples"] != 32768):
        raise ValueError("Changed the calibrated projection, teacher or registered audio window")
    render = gpu_renderer(plan,peers,donors,knots,device)
    sl = slice(pilot.SCORE_START,clips.CLIP-pilot.TAIL)
    natural = torch.stack([media[k] for k in ROLES])
    isolated = torch.zeros_like(natural)
    isolated[2].copy_(natural[2])
    kinds = (("natural",media["mixture"],natural),("vocal_solo",natural[2],isolated),("vocal_absent",media["mixture"]-natural[2],natural-isolated))
    measurements = {}
    for key,wave,source in kinds:
        estimates, facts = waveforms(wave.numpy(),render,device)
        ref = source[...,sl].to(device,torch.float64)
        data = {k:torch.from_numpy(y[...,sl]).to(device,torch.float64) for k,y in estimates.items()}
        errors = {k:(v-ref).square().sum((-1,-2)).tolist() for k,v in data.items()}
        target = data["offline_vocal"][2]
        energies = {k:(v[2]-target).square().sum().item() for k,v in data.items()}
        original = estimates["original"]
        for y in estimates.values():
            if not np.array_equal(y[:2],original[:2]) or not np.array_equal(y[3],wave.numpy()-((y[0]+y[1])+y[2])):
                raise ArithmeticError("Changed frozen rhythm or lost physical mixture closure")
        hashes = {k:checkpoint.state_sha256(dict(zip(ROLES,map(torch.from_numpy,y),strict=True))) for k,y in estimates.items()}
        measurements[key] = dict(mix_energy=wave[...,sl].to(device,torch.float64).square().sum().item(), target_energy=ref.square().sum((-1,-2)).tolist(),
            frames=ref.shape[-1],errors=errors,to_teacher=energies,source_sha256=hashes,exact_rhythm=True,exact_residual=True,**facts)
    return dict(views=measurements,scored_frames=clips.CLIP-pilot.SCORE_START-pilot.TAIL,optimizer_updates=0,model="joint_remix",distinct_model_renders=9)


def summarize(cases):
    by_artist = defaultdict(list)
    for row in cases:
        item = row["item"]
        if item["root"] not in ("commercial_training","musdb18hq_train","moisesdb_train"):
            raise ValueError("Unregistered training domain")
        domain = "commercial" if item["root"]=="commercial_training" else "studio"
        by_artist[domain,item["artist"]].append(row)
    artists = {"commercial":{},"studio":{}}
    for (domain,artist),group in sorted(by_artist.items()):
        if len(group)!=2:
            raise ValueError("Expected two distinct training excerpts per artist")
        natural = [r["views"]["natural"] for r in group]
        movement = math.fsum(v["to_teacher"]["original"] for v in natural)
        remaining = math.fsum(v["to_teacher"]["reachable"] for v in natural)
        floor = max(1e-24,1e-8*math.fsum(v["mix_energy"] for v in natural))
        scores = pilot.artist_scores(group,"reachable","original")
        ceiling = pilot.artist_scores(group,"offline_vocal","original")
        retained = 1.-remaining/movement if movement>floor else None
        artists[domain][artist] = dict(retained=retained,reachable=scores,offline_vocal=ceiling)
    summaries, checks = {}, {}
    for domain, rows in artists.items():
        def estimate(values):
            samples = np.asarray([v for v in values if v is not None],np.float64)
            if not len(samples):
                return dict(artists=0,mean=None,ci95=[None,None])
            rng = np.random.default_rng(SEED)
            means = rng.choice(samples,(20000,len(samples)),replace=True).mean(1)
            return dict(artists=len(samples),mean=float(samples.mean()),ci95=np.percentile(means,[2.5,97.5]).tolist())
        reach = {k:estimate([v["reachable"][k] for v in rows.values()]) for k in pilot.METRICS}
        teacher = {k:estimate([v["offline_vocal"][k] for v in rows.values()]) for k in pilot.METRICS}
        capacity = estimate([v["retained"] for v in rows.values()])
        enough = min(capacity["artists"],*(reach[k]["artists"] for k in METRICS[1:]))>=20
        checks[domain] = dict(coverage=enough, movement=enough and capacity["mean"]>=.40 and capacity["ci95"][0]>=.25,
            vocals=enough and reach["vocals"]["mean"]>=.020 and reach["vocals"]["ci95"][0]>0, other=enough and reach["other"]["mean"]>=0,
            interventions=enough and min(reach[k]["mean"] for k in ("vocal_solo","vocal_absent"))>=-.030,
            rhythm_and_residual=all(v["exact_residual"] and v["exact_rhythm"] for case in cases for v in case["views"].values()))
        summaries[domain] = dict(enrolled=len(rows),retained=capacity,reachable=reach,offline_vocal=teacher)
    return artists,summaries,checks


if __name__ == "__main__":
    clips.main(schema=SCHEMA,measure_clip=measure,summarize_cases=summarize)
