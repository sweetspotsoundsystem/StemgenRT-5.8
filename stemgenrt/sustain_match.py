"""Pre-inference selection and energy matching of recorded stem exchanges during sustained bass."""
from itertools import combinations
import math

import numpy as np

from . import stem_swap as swap

CONDITION = "bass_sustain"
MIN_HOPS = 35
MAX_GAP_DB = 6.
POWER_FLOOR = 1e-5


def reference_pair(first, second, warm):
    masks = swap.reference_masks(first, second, warm)
    selected = masks[CONDITION]
    count = int(selected.sum())
    if count < MIN_HOPS:
        return None, masks
    energies = []
    for name in ("drums", "bass"):
        first_wave = np.asarray(first[name])[..., warm:].astype(np.float64)
        second_wave = np.asarray(second[name])[..., warm:].astype(np.float64)
        diff = (second_wave - first_wave).reshape(2, -1, swap.HOP)[:, selected]
        energies.append(float(np.square(diff).mean()))
    if min(energies) <= POWER_FLOOR:
        return None, masks
    gap = 10. * math.log10(energies[0] / energies[1])
    if abs(gap) > MAX_GAP_DB:
        return None, masks
    gains = [math.sqrt(min(energies) / x) for x in energies]
    return dict(hops=count, power=energies, natural_gap_db=gap, drum_gain=gains[0], bass_gain=gains[1]), masks


def disjoint_pairs(candidates, size=8):
    """Maximize coverage of distinct passages, then minimize the total level adjustment."""
    def search(available):
        if len(available) < 2:
            return ()
        i, *others = available
        options = [search(others)]
        for j in others:
            if (i, j) in candidates:
                remain = [n for n in others if n != j]
                options.append(((i, j), *search(remain)))
        def order(pairs):
            gap = sum(abs(candidates[k]["natural_gap_db"]) for k in pairs)
            return -len(pairs), gap, pairs
        return min(options, key=order)
    return search(list(range(size)))


def screen(crops, warm):
    choices = {}
    for i, j in combinations(range(len(crops)), 2):
        item, _ = reference_pair(crops[i], crops[j], warm)
        if item is not None:
            choices[i, j] = item
    selected = [dict(indices=list(ij), **choices[ij]) for ij in disjoint_pairs(choices, len(crops))]
    return selected, len(choices)


def balanced_crossing(first, second, pair, warm):
    gains = (pair["drum_gain"], pair["bass_gain"])
    if min(gains) <= 0 or max(gains) != 1 or min(gains) < 10 ** (-MAX_GAP_DB / 20) - 1e-12:
        raise ValueError("Unregistered reference gain")
    def scale(passage):
        d = passage["drums"]; b = passage["bass"]
        return {"mixture": passage["mixture"] + (gains[0]-1)*d + (gains[1]-1)*b,
                "drums": gains[0]*d, "bass": gains[1]*b}
    return swap.crossing(scale(first), scale(second), warm)


def measured_gap(energy):
    a = energy["drums_into_bass"][CONDITION]["changed_energy"]
    b = energy["bass_into_drums"][CONDITION]["changed_energy"]
    if min(a, b) <= 0:
        raise ValueError("Silent reference swap")
    return 10 * math.log10(a/b)
