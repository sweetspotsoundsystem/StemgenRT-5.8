"""Screen offline rate and sample-origin ensembles on registered training-only excerpts."""
from collections import defaultdict
import math

import numpy as np
import torch

from . import checkpoint, fader_null, parallel_residual_vocals as native
from . import rate_shift_ensemble as ensemble, vocal_consensus_oracle as clips

SCHEMA = "offline-rate-shift-ensemble-v1"
SEED = 20261391
MODES = ("rate", "offset")
ROLES = fader_null.SOURCES
SCORE_START = 120832
TAIL = 1024
METRICS = (*ROLES, "four_stems", "vocal_solo", "vocal_absent")


@torch.inference_mode()
def measure(plan, media, peers, donors, knots, device):
    rule = plan["objective"]
    if (torch.device(device).type != "cuda" or plan["vocal_stream_block_samples"] != 32768
            or not plan["refine_vocal_roundoff"] or rule["rates"] != list(map(list, ensemble.RATES))
            or rule["offset_samples"] != list(ensemble.OFFSETS) or rule["tail_samples"] != TAIL
            or rule["score_start"] != SCORE_START or rule["seed"] != SEED):
        raise ValueError("Changed the registered physical renderer")
    return measure_views(plan, media, peers, donors, knots, device, ensemble.offline_views, 15)


@torch.inference_mode()
def measure_views(plan, media, peers, donors, knots, device, combine, number_of_renders):
    """Measure physical targets on the GPU with a supplied mixture-only ensemble."""
    if torch.device(device).type != "cuda":
        raise ValueError("Physical ensemble evaluation requires CUDA")
    schedule, expert = donors["joint"]
    def render(wave):
        return native.render(peers, torch.from_numpy(wave)[None], device, plan["teacher_gain"], expert, knots,
            schedule, refine_roundoff=True, block=32768)[0].numpy()

    def energy(x):
        return x.double().square().sum((-1, -2)).cpu().tolist()

    stems = torch.stack([media[k] for k in ROLES])
    v = ROLES.index("vocals")
    active = slice(SCORE_START, clips.CLIP - TAIL)
    measurements = {}
    for kind in ("natural", "vocal_solo", "vocal_absent"):
        alone = torch.zeros_like(stems)
        alone[v].copy_(stems[v])
        if kind == "natural":
            wave, truth = media["mixture"], stems
        elif kind == "vocal_solo":
            wave, truth = stems[v], alone
        else:
            wave, truth = media["mixture"] - stems[v], stems - alone
        outputs = combine(wave.numpy(), render)
        ref = truth[..., active].to(device=device, dtype=torch.float64)
        record = dict(mix_energy=energy(wave[..., active].to(device)), target_energy=energy(ref),
                      frames=ref.shape[-1], errors={}, source_sha256={}, additive={})
        for key, data in outputs.items():
            y = torch.from_numpy(data)
            if not torch.equal(y[3], wave - ((y[0] + y[1]) + y[2])):
                raise ArithmeticError("Lost sample-exact mixture closure")
            record["errors"][key] = energy(y[..., active].to(device, torch.float64) - ref)
            record["source_sha256"][key] = checkpoint.state_sha256(dict(zip(ROLES, y, strict=True)))
            record["additive"][key] = True
        measurements[kind] = record
    return dict(views=measurements, scored_frames=clips.CLIP - SCORE_START - TAIL,
                optimizer_updates=0, model="joint_remix", distinct_model_renders=number_of_renders)


def artist_scores(rows, arm, reference):
    natural = [r["views"]["natural"] for r in rows]
    def improve(samples, index, *, absent=False):
        mix = math.fsum(x["mix_energy"] for x in samples)
        truth = math.fsum(x["target_energy"][index] for x in samples)
        if mix <= 1e-8 or (not absent and truth < 1e-5 * mix):
            return None
        floor = max(1e-24, 1e-8 * mix)
        before = math.fsum(x["errors"][reference][index] for x in samples)
        after = math.fsum(x["errors"][arm][index] for x in samples)
        return 10. * math.log10((before + floor) / (after + floor))
    scores = {role: improve(natural, i) for i,role in enumerate(ROLES)}
    four = [scores[k] for k in ROLES]
    scores["four_stems"] = None if None in four else math.fsum(four) / 4
    for view in ("vocal_solo","vocal_absent"):
        scores[view] = improve([r["views"][view] for r in rows], ROLES.index("vocals"), absent=view=="vocal_absent")
    return scores


def interval(values):
    data = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if not len(data):
        return dict(artists=0, mean=None, lower=None)
    rng = np.random.default_rng(SEED)
    means = rng.choice(data, size=(20000, len(data)), replace=True).mean(axis=1)
    return dict(artists=len(data), mean=float(data.mean()), lower=float(np.percentile(means, 2.5)))


def summarize(cases):
    by_artist = defaultdict(list)
    for row in cases:
        item = row["item"]
        if item["root"] not in ("commercial_training","musdb18hq_train","moisesdb_train"):
            raise ValueError("Unknown training corpus")
        domain = "commercial" if item["root"] == "commercial_training" else "studio"
        by_artist[domain, item["artist"]].append(row)
    if not by_artist or any(len(rows) != 2 for rows in by_artist.values()):
        raise ValueError("The pilot needs two registered excerpts per artist")
    pairs = (("rate", "original"), ("offset", "original"), ("rate", "offset"))
    artists, domains = {}, {}
    for (root, name), rows in sorted(by_artist.items()):
        artists.setdefault(root, {})[name] = {f"{a}_vs_{b}":artist_scores(rows,a,b) for a,b in pairs}
    if set(artists) != {"commercial","studio"}:
        raise ValueError("Expected both training domains")
    for root, singers in artists.items():
        comparisons = {}
        for a,b in pairs:
            key = f"{a}_vs_{b}"
            comparisons[key] = {metric:interval([r[key][metric] for r in singers.values()]) for metric in METRICS}
        checks = {}
        for arm in MODES:
            stats = comparisons[arm+"_vs_original"]
            enough = all(v["artists"] >= 20 for v in stats.values())
            checks[arm] = dict(coverage=enough, four=enough and stats["four_stems"]["mean"] >= .05 and stats["four_stems"]["lower"] > 0,
                vocals=enough and stats["vocals"]["mean"] >= .02, other=enough and stats["other"]["mean"] >= 0.,
                rhythm=enough and min(stats[k]["mean"] for k in ("drums","bass")) >= -.02,
                guards=enough and min(stats[k]["mean"] for k in ("vocal_solo","vocal_absent")) >= -.03)
        domains[root] = dict(artists=len(singers), comparisons=comparisons, criteria=checks)
    eligible = [a for a in MODES if all(all(d["criteria"][a].values()) for d in domains.values())]
    if len(eligible) == 2:
        prefer_rate = all(d["comparisons"]["rate_vs_offset"]["four_stems"]["mean"] >= .02
                          and d["comparisons"]["rate_vs_offset"]["four_stems"]["lower"] > 0 for d in domains.values())
        winner = "rate" if prefer_rate else "offset"
    else:
        winner = eligible[0] if eligible else None
    domains["screen"] = dict(eligible=eligible, selected_for_full_songs=winner)
    return artists, domains, {"screen":{"candidate_for_full_songs":winner is not None}}


if __name__ == "__main__":
    clips.main(schema=SCHEMA, measure_clip=measure, summarize_cases=summarize)
