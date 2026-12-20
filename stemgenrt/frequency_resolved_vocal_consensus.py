"""Measure frequency-specific vocal moves supported by both isolated reference stems."""
from collections import defaultdict
from functools import partial
import math

import torch

from . import vocal_consensus_oracle as scalar


SCHEMA = "frequency-resolved-vocal-consensus-v1"
RATE = 44100
BANDS_HZ = (180, 700, 2800)
STEMS = ("vocals", "other")


@torch.no_grad()
def frequency_target(vocal, alternate, truth, implied, window=scalar.WINDOW):
    """Move each band's scalar coefficient only while both reference errors decrease."""
    if window != scalar.WINDOW:
        raise ValueError("Frequency boundaries require the registered 4096-sample window")
    scalar_target, stats = scalar.consensus_windows(vocal, alternate, truth, implied, window)
    anchor, other_end, voice, residual = [v.double().unflatten(-1, (-1, window)) for v in
                                          (vocal, alternate, truth, implied)]
    spectra = [torch.fft.rfft(v, norm="ortho") for v in (other_end-anchor, voice-anchor, residual-anchor)]
    direction, *errors = spectra
    edges = (0, *(math.ceil(hz*window/RATE) for hz in BANDS_HZ), window//2+1)
    multiplicity = torch.full_like(direction.real[0,0], 2.)
    multiplicity[0] = multiplicity[-1] = 1.
    energy, voice_dot, other_dot = [], [], []
    for left, right in zip(edges[:-1], edges[1:], strict=True):
        portion = direction[..., left:right]
        weighted = portion.conj() * multiplicity[left:right]
        for values, operand in zip((energy, voice_dot, other_dot), (direction, *errors), strict=True):
            values.append((weighted * operand[..., left:right]).real.sum((0, 2)))
    energy, voice_dot, other_dot = [torch.stack(values, dim=-1) for values in (energy, voice_dot, other_dot)]
    start = stats["fraction"][:, None]
    safe_energy = torch.where(energy > 0., energy, 1.)
    low = torch.minimum(voice_dot, other_dot) / safe_energy
    high = torch.maximum(voice_dot, other_dot) / safe_energy
    coefficients = torch.minimum(torch.maximum(start, low), high).clamp(0., 1.)
    coefficients = torch.where(energy > 0., coefficients, start)
    moves = [direction[..., left:right] * coefficients[None, :, band:band+1]
             for band, (left, right) in enumerate(zip(edges[:-1], edges[1:], strict=True))]
    movement = torch.fft.irfft(torch.cat(moves, dim=-1), n=window, norm="ortho")
    target = anchor + movement
    adapted = ((energy > 0.) & (energy >= .01*energy.sum(-1, keepdim=True))
               & ((coefficients-start).abs() > 1e-6)).any(-1)
    stats.update(band_energy=energy, band_vocal_dot=voice_dot, band_other_dot=other_dot,
                 band_fraction=coefficients, adapted=adapted)
    for stem, reference, dot in zip(STEMS, (voice, residual), (voice_dot, other_dot), strict=True):
        previous = stats.pop(stem+"_oracle")
        error = (target-reference).square().sum((0, 2))
        predicted = stats[stem+"_joint"] + (coefficients.square()*energy - 2.*coefficients*dot).sum(-1)
        tolerance = 512.*torch.finfo(torch.float64).eps*(stats[stem+"_joint"]+energy.sum(-1)).clamp_min(1e-24)
        if not torch.all((error-previous <= tolerance) & ((error-predicted).abs() <= tolerance)):
            raise ArithmeticError("A band correction violated the physical error or Parseval identity")
        stats[stem+"_scalar"], stats[stem+"_band"] = previous, error
    return target.reshape_as(scalar_target), stats


def summarize(cases):
    groups = defaultdict(list)
    for row in cases:
        item = row["item"]
        domain = "commercial" if item["root"] == "commercial_training" else "studio"
        groups[domain, item["artist"]].append(row["window_data"])
    comparisons = {"band_vs_joint": ("band","joint"), "band_vs_scalar": ("band","scalar"),
                   "scalar_vs_joint": ("scalar","joint"), "balanced_vs_joint": ("balanced","joint")}
    artists = []
    for (domain, artist), clips in sorted(groups.items()):
        if len(clips) != 2 or any(len(c["fraction"]) != 16 for c in clips):
            raise ValueError("Expected two complete physical excerpts per artist")

        def total(key):
            return math.fsum(x for clip in clips for x in clip[key])

        gains = {name: {stem: 10.*math.log10(max(total(stem+"_"+old),1e-24)/max(total(stem+"_"+new),1e-24))
                        for stem in STEMS} for name, (new, old) in comparisons.items()}
        eligible = all(total(s+"_signal") > 2e-5*2*(scalar.CLIP-scalar.WARM) for s in STEMS)
        artists.append(dict(domain=domain,artist=artist,gains=gains,eligible=eligible,
                            windows=32,adapted=int(total("adapted"))))
    domains, criteria = {}, {}
    for name in ("commercial","studio"):
        rows = [r for r in artists if r["domain"] == name]
        good = [r for r in rows if r["eligible"]]
        n = len(good)
        gains = {key: {s: math.fsum(r["gains"][key][s] for r in good)/n if n else None for s in STEMS}
                 for key in comparisons}
        positive = sum(all(r["gains"]["band_vs_scalar"][s] > 0 for s in STEMS) for r in good)
        moved, windows = sum(r["adapted"] for r in rows), sum(r["windows"] for r in rows)
        domains[name] = dict(artists=len(rows),eligible=n,gains=gains,jointly_improved=positive,
                             windows=windows,adapted=moved)
        criteria[name] = dict(coverage=n>=20,
                              vocals=bool(n) and gains["band_vs_joint"]["vocals"] >= .010,
                              other=bool(n) and gains["band_vs_joint"]["other"] >= .025,
                              additional_vocals=bool(n) and gains["band_vs_scalar"]["vocals"] >= .004,
                              additional_other=bool(n) and gains["band_vs_scalar"]["other"] >= .008,
                              artists=bool(n) and positive >= .60*n,
                              movement=bool(windows) and moved >= .15*windows)
    return artists, domains, criteria


if __name__ == "__main__":
    scalar.main(schema=SCHEMA, measure_clip=partial(scalar.measure, target_fn=frequency_target), summarize_cases=summarize)
