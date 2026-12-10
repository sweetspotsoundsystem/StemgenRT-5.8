"""Compare two attainable vocal targets with the original rhythm stems held fixed."""
from collections import defaultdict

import numpy as np
import torch

from . import checkpoint, native_vocal_reachability as reach
from . import rate_shift_ensemble as ensemble, rate_shift_screen as pilot, vocal_consensus_oracle as clips

SCHEMA = "rhythm-compensated-vocal-target-v1"
SEED = 20261423
ARMS = ("original", "vocal_only", "rhythm_compensated")
PAIRS = ((ARMS[1], ARMS[0]), (ARMS[2], ARMS[0]), (ARMS[2], ARMS[1]))


def compensated_voice(original, teacher):
    """Project the offline vocal and residual onto the original rhythm stems."""
    if (original.ndim != 3 or original.shape[:2] != (4, 2) or teacher.shape != original.shape
            or min(original.shape) < 1 or original.dtype != np.float32 or teacher.dtype != np.float32):
        raise ValueError("Expected two aligned sets of four stereo float32 stems")
    rhythm_change = teacher[:2].astype(np.float64) - original[:2]
    return (teacher[2].astype(np.float64) + .5 * rhythm_change.sum(axis=0)).astype(np.float32)


def waveforms(wave, render, device):
    anchor = []
    def separate(x):
        physical, parent = render(x)
        if not anchor:
            if parent.shape != wave.shape or parent.dtype != np.float32:
                raise ValueError("Missing the aligned first-stage vocal")
            anchor.append(torch.from_numpy(parent)[None].to(device))
        return physical

    outputs = ensemble.offline_views(wave, separate, ("offset",))
    original, teacher = outputs["original"], outputs["offset"]
    m = torch.from_numpy(wave)[None].to(device)
    parent = anchor[0]
    rendered = {"original": original}
    certificates = {}
    for key, target in (("vocal_only", teacher[2]), ("rhythm_compensated", compensated_voice(original, teacher))):
        limited, _ = reach.inverse_target(m, parent, torch.from_numpy(target)[None].to(device))
        v = limited[0].cpu().numpy()
        d, b = original[:2]
        rendered[key] = np.stack((d, b, v, wave - ((d + b) + v)))
        ratios = reach.bounds.bound_ratios(m, parent, limited)
        if not torch.all(torch.isfinite(ratios) & (ratios >= 0) & (ratios <= 10**(.05/10)*(1+1e-14))):
            raise ArithmeticError("Attainable output exceeded the original per-hop bounds")
        certificates[key] = dict(target_sha256=checkpoint.state_sha256({"vocals":torch.from_numpy(target)}),
                                 worst_vocal_ratios=ratios.tolist())
    facts = dict(parent_sha256=checkpoint.state_sha256({"vocals":parent}), certificates=certificates,
                 teacher_sha256=checkpoint.state_sha256(dict(zip(pilot.ROLES,map(torch.from_numpy,teacher),strict=True))))
    return rendered, facts, teacher


@torch.inference_mode()
def measure(plan, media, peers, donors, knots, device):
    rule = plan["objective"]
    if ((rule["seed"], rule["rhythm_fraction"], rule["native_gain"], rule["shrinkage"], rule["bound_db"],
         rule["offset_samples"], rule["teacher_weights"], rule["score_start"], rule["tail_samples"], rule["floor_power_ratio"])
            != (SEED, .5, reach.GAIN, reach.SHRINK, reach.bounds.BOUND_DB, list(ensemble.OFFSETS), [.5,.25,.25],
                pilot.SCORE_START, pilot.TAIL, 1e-8)
            or not plan["refine_vocal_roundoff"] or plan["vocal_stream_block_samples"] != 32768):
        raise ValueError("Changed the teacher, fixed rhythm projection or registered window")
    render = reach.gpu_renderer(plan, peers, donors, knots, device)
    score = slice(pilot.SCORE_START, clips.CLIP-pilot.TAIL)
    refs = torch.stack([media[k] for k in pilot.ROLES])
    solo = torch.zeros_like(refs)
    solo[2].copy_(refs[2])
    cases = (("natural", media["mixture"], refs), ("vocal_solo", refs[2], solo),
             ("vocal_absent", media["mixture"]-refs[2], refs-solo))
    views = {}
    for kind, mixture, source in cases:
        wave = mixture.numpy()
        stems, facts, teacher = waveforms(wave, render, device)
        raw = source[...,score].to(device,torch.float64)
        pair = torch.from_numpy(teacher[2:,...,score]).to(device,torch.float64)
        errors, pair_error, hashes = {}, {}, {}
        for arm, value in stems.items():
            if not np.array_equal(value[:2],stems["original"][:2]) or not np.array_equal(value[3],wave-((value[0]+value[1])+value[2])):
                raise ArithmeticError("Frozen rhythm or waveform closure changed")
            tensor = torch.from_numpy(value)
            scored = tensor[...,score].to(device,torch.float64)
            errors[arm] = (scored-raw).square().sum((-1,-2)).tolist()
            pair_error[arm] = (scored[2:]-pair).square().sum().item()
            hashes[arm] = checkpoint.state_sha256(dict(zip(pilot.ROLES,tensor,strict=True)))
        views[kind] = dict(errors=errors,pair_error=pair_error,source_sha256=hashes,
            mix_energy=mixture[...,score].to(device,torch.float64).square().sum().item(),
            target_energy=raw.square().sum((-1,-2)).tolist(),frames=raw.shape[-1],
            exact_rhythm=True,exact_residual=True,**facts)
    return dict(views=views,scored_frames=clips.CLIP-pilot.SCORE_START-pilot.TAIL,
                distinct_model_renders=9,optimizer_updates=0,model="joint_remix")


def interval(values):
    data = np.asarray([v for v in values if v is not None],np.float64)
    if not len(data):
        return dict(artists=0,mean=None,ci95=[None,None])
    draws = np.random.default_rng(SEED).choice(data,(20000,len(data)),replace=True).mean(1)
    return dict(artists=len(data),mean=float(data.mean()),ci95=np.quantile(draws,[.025,.975]).tolist())


def decisions(domain, summary, exact):
    candidate = summary["rhythm_compensated_vs_original"]
    control = summary["rhythm_compensated_vs_vocal_only"]
    decided = ("four_stems","vocals","other","vocal_solo","vocal_absent")
    enough = min(*(candidate[k]["artists"] for k in decided),control["other"]["artists"],control["vocals"]["artists"])>=20
    voice, other, four = (candidate[k] for k in ("vocals","other","four_stems"))
    additional = control["other"]
    return dict(coverage=enough, four=enough and four["mean"]>=.010 and four["ci95"][0]>0,
                vocals=enough and voice["mean"]>=.020 and voice["ci95"][0]>0,
                other=enough and other["mean"]>=.005 and other["ci95"][0]>=-.015,
                guards=enough and min(candidate[k]["mean"] for k in decided[-2:])>=-.030,
                control_other=enough and (additional["mean"]>=.005 and additional["ci95"][0]>0
                                         if domain=="commercial" else additional["mean"]>=-.005),
                control_vocals=enough and control["vocals"]["mean"]>=-.015,rhythm_and_residual=exact)


def summarize(cases):
    grouped = defaultdict(list)
    for row in cases:
        item = row["item"]
        if item["root"] not in ("commercial_training","musdb18hq_train","moisesdb_train"):
            raise ValueError("Unknown training domain")
        domain = "commercial" if item["root"]=="commercial_training" else "studio"
        grouped[domain,item["artist"]].append(row)
    artists = {"commercial":{},"studio":{}}
    for (domain, artist), rows in sorted(grouped.items()):
        if len(rows)!=2:
            raise ValueError("Expected two registered excerpts for every artist")
        artists[domain][artist] = {a+"_vs_"+b:pilot.artist_scores(rows,a,b) for a,b in PAIRS}
    domains, criteria = {}, {}
    exact = all(v["exact_rhythm"] and v["exact_residual"] for row in cases for v in row["views"].values())
    for domain, rows in artists.items():
        tables = {}
        for a,b in PAIRS:
            key = a+"_vs_"+b
            tables[key] = {metric:interval(v[key][metric] for v in rows.values()) for metric in pilot.METRICS}
        domains[domain] = dict(enrolled=len(rows),comparisons=tables)
        criteria[domain] = decisions(domain,tables,exact)
    return artists, domains, criteria


if __name__ == "__main__":
    clips.main(schema=SCHEMA,measure_clip=measure,summarize_cases=summarize)
