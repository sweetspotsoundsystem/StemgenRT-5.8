"""Test whether two model passes retain most of the released three-pass gain."""
from collections import defaultdict

import numpy as np
import torch

from . import half_hop_ensemble as audio, rate_shift_screen as pilot, vocal_consensus_oracle as clips

SCHEMA = "half-hop-two-pass-v1"
SEED = 20261437
PAIRS = (("offset","original"),("two_pass","original"),("two_pass","offset"))


@torch.inference_mode()
def measure(plan,media,peers,donors,knots,device):
    rule = plan["objective"]
    if ((rule["seed"],rule["half_hop"],rule["weights"],rule["reference_offsets"],rule["reference_weights"],
         rule["score_start"],rule["tail_samples"],rule["floor_power_ratio"]) !=
        (SEED,audio.LEAD,[.5,.5],list(audio.ensemble.OFFSETS),[.5,.25,.25],pilot.SCORE_START,pilot.TAIL,1e-8)
            or plan["vocal_stream_block_samples"] != 32768 or not plan["refine_vocal_roundoff"]):
        raise ValueError("Changed the two-pass separator or acoustic windows")
    return pilot.measure_views(plan,media,peers,donors,knots,device,audio.views,12)


def interval(values):
    xs = np.asarray([v for v in values if v is not None],np.float64)
    if not len(xs):
        return dict(artists=0,mean=None,ci95=[None,None])
    draws = np.random.default_rng(SEED).choice(xs,(20000,len(xs)),replace=True).mean(1)
    return dict(artists=len(xs),mean=float(xs.mean()),ci95=np.percentile(draws,[2.5,97.5]).tolist())


def summarize(cases):
    groups = defaultdict(list)
    for case in cases:
        item = case["item"]
        if item["root"] not in ("commercial_training","musdb18hq_train","moisesdb_train"):
            raise ValueError("Unexpected training corpus")
        domain = "commercial" if item["root"]=="commercial_training" else "studio"
        groups[domain,item["artist"]].append(case)
    artists = {"studio":{},"commercial":{}}
    for (domain,artist),cuts in sorted(groups.items()):
        if len(cuts) not in (1,2):
            raise ValueError("The pilot allows one or two fresh excerpts per artist")
        scores = {a+"_vs_"+b:pilot.artist_scores(cuts,a,b) for a,b in PAIRS}
        two,three=(scores[k]["four_stems"] for k in ("two_pass_vs_original","offset_vs_original"))
        contrast = None if two is None or three is None else two-.7*three
        artists[domain][artist]=dict(excerpts=len(cuts),comparisons=scores,seventy_percent_contrast=contrast)
    domains, decisions = {}, {}
    for domain,contributors in artists.items():
        def tables(rows):
            comparisons = {a+"_vs_"+b:{k:interval(v["comparisons"][a+"_vs_"+b][k] for v in rows)
                                       for k in pilot.METRICS} for a,b in PAIRS}
            return dict(comparisons=comparisons,seventy_percent_contrast=interval(v["seventy_percent_contrast"] for v in rows))
        rows = list(contributors.values())
        table=tables(rows)
        double=[v for v in rows if v["excerpts"]==2]
        domains[domain]=dict(artists=len(rows),two_excerpts=len(double),one_excerpt=len(rows)-len(double),
                             two_excerpt_subset=tables(double),**table)
        scores=table["comparisons"];native=scores["two_pass_vs_original"];released=scores["two_pass_vs_offset"]["four_stems"]
        contrast=table["seventy_percent_contrast"];four=native["four_stems"]
        enough=min([v["artists"] for m in scores.values() for v in m.values()]+[contrast["artists"]])>=20
        decisions[domain]=dict(coverage=enough,four=enough and four["mean"]>=.025 and four["ci95"][0]>0,
            vocals_other=enough and min(native[k]["mean"] for k in ("vocals","other"))>=.015,
            rhythm=enough and min(native[k]["mean"] for k in ("drums","bass"))>=-.010,
            guards=enough and min(native[k]["mean"] for k in ("vocal_absent","vocal_solo"))>=-.080,
            retained=enough and contrast["mean"]>=0 and contrast["ci95"][0]>=-.010,
            versus_released=enough and released["mean"]>=-.020 and released["ci95"][0]>=-.050)
    return artists,domains,decisions


if __name__=="__main__":
    clips.main(schema=SCHEMA,measure_clip=measure,summarize_cases=summarize)
