"""Score equal and locally adaptive mixtures of the same three native sample origins."""
from collections import defaultdict

import numpy as np
import torch

from . import rate_shift_screen as pilot, sample_origin_consensus as audio
from . import vocal_consensus_oracle as clips

SCHEMA = "sample-origin-consensus-v1"
SEED = 20261407
CANDIDATES = ("uniform", "adaptive")
PAIRS = (("offset", "original"), ("uniform", "original"), ("adaptive", "original"),
         ("uniform", "offset"), ("adaptive", "offset"), ("adaptive", "uniform"))


@torch.inference_mode()
def measure(plan, media, peers, donors, knots, device):
    rule = plan["objective"]
    settings = (rule["seed"], tuple(rule["offset_samples"]), rule["weight_hop"], rule["weight_half_window"],
                rule["relative_variance_floor"], rule["absolute_variance_floor"], rule["equal_weight_fraction"],
                rule["score_start"], rule["tail_samples"], rule["reference_weights"], rule["uniform_weights"])
    if settings != (SEED, audio.OFFSETS, audio.WEIGHT_HOP, audio.HALF_WINDOW, audio.RELATIVE_FLOOR,
                    audio.ABSOLUTE_FLOOR, audio.EQUAL_FRACTION, pilot.SCORE_START, pilot.TAIL, [.5,.25,.25], [1./3.]*3):
        raise ValueError("Changed registered sample-origin weights or acoustic windows")
    if plan["vocal_stream_block_samples"] != 32768 or not plan["refine_vocal_roundoff"]:
        raise ValueError("Expected the verified native generalist")
    return pilot.measure_views(plan, media, peers, donors, knots, device, audio.separated_views, 9)


def interval(values):
    data = np.asarray([v for v in values if v is not None], np.float64)
    if not data.size:
        return dict(artists=0, mean=None, ci95=[None,None], ci975=[None,None])
    rng = np.random.default_rng(SEED)
    means = rng.choice(data, (20000,len(data)), replace=True).mean(axis=1)
    a,b,c,d = np.percentile(means,[1.25,2.5,97.5,98.75]).tolist()
    return dict(artists=len(data), mean=float(data.mean()), ci95=[b,c], ci975=[a,d])


def criteria(table, arm):
    delta = table[arm + "_vs_offset"]
    absolute = table[arm + "_vs_original"]["four_stems"]
    covered = all(x["artists"] >= 20 for x in delta.values()) and absolute["artists"] >= 20
    row = delta["four_stems"]
    checks = dict(coverage=covered, four=covered and row["mean"] >= .003 and row["ci975"][0] > 0,
                  stems=covered and min(delta[k]["mean"] for k in pilot.ROLES) >= -.005,
                  vocals_solo_absent=covered and min(delta[k]["mean"] for k in ("vocal_solo","vocal_absent")) >= -.030,
                  absolute=covered and absolute["mean"] >= .040)
    if arm == "adaptive":
        v = table["adaptive_vs_uniform"]["four_stems"]
        checks["versus_uniform"] = v["artists"] >= 20 and v["mean"] >= .003 and v["ci975"][0] > 0
    return checks


def summarize(cases):
    by_artist = defaultdict(list)
    for row in cases:
        item = row["item"]
        if item["root"] not in ("commercial_training","musdb18hq_train","moisesdb_train"):
            raise ValueError("Unknown training recording")
        domain = "commercial" if item["root"] == "commercial_training" else "studio"
        by_artist[domain, item["artist"]].append(row)
    artists = {"commercial":{}, "studio":{}}
    for (domain, artist), rows in sorted(by_artist.items()):
        if len(rows) != 2:
            raise ValueError("A paired artist needs exactly two registered excerpts")
        artists[domain][artist] = {a+"_vs_"+b:pilot.artist_scores(rows,a,b) for a,b in PAIRS}
    domains = {}
    for domain, singers in artists.items():
        if not singers:
            raise ValueError("A training domain is empty")
        table = {a+"_vs_"+b:{k:interval([r[a+"_vs_"+b][k] for r in singers.values()]) for k in pilot.METRICS} for a,b in PAIRS}
        checks = {a:criteria(table,a) for a in CANDIDATES}
        domains[domain] = dict(artists=len(singers), comparisons=table, criteria=checks)
    eligible = [a for a in CANDIDATES if all(all(d["criteria"][a].values()) for d in domains.values())]
    winner = eligible[-1] if eligible else None
    domains["screen"] = dict(eligible=eligible, selected_for_full_songs=winner)
    return artists, domains, {"screen":{"candidate_for_full_songs":bool(eligible)}}


if __name__ == "__main__":
    clips.main(schema=SCHEMA, measure_clip=measure, summarize_cases=summarize)
