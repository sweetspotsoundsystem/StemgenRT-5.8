"""Artist-paired scores for frozen rhythm and accompaniment interventions."""
from collections import defaultdict

import numpy as np
import torch

from .rhythm_sum import HOP, SR

ROLES = ("drums", "bass", "vocals", "other")
PARENTS = ("three", "five")
VOCAL = ("guide", "residual", "reference", "level_control")
KINDS = ("natural",) + tuple(f"{s}_{k}" for s in ROLES for k in ("solo", "absent"))
SCHEMA = "frozen-joint-rhythm-v1"
SEED = 2026121201
START = 90624
LENGTH = 311296
END = START + 5 * SR
BANDS = ((20, 250), (250, 2500), (2500, SR // 2))


def intervention(media, kind):
    """Perturb the physical input, including all pre-roll. Return aligned targets."""
    if kind not in KINDS:
        raise ValueError("Unknown intervention")
    truth = torch.stack([media[s] for s in ROLES], dim=-3)
    if kind == "natural":
        return media["mixture"], truth
    name, mode = kind.split("_")
    index = ROLES.index(name)
    isolated = torch.zeros_like(truth)
    isolated[..., index, :, :] = truth[..., index, :, :]
    if mode == "solo":
        return media[name], isolated
    return media["mixture"] - media[name], truth - isolated


def power(x):
    return x.double().square().sum((-1, -2))


def one_second(x):
    return x.unflatten(-1, (-1, SR)).transpose(-3, -2)


def sum_energy(x):
    return power(x[..., START:END])


def details(error, truth_power):
    """Natural examples only. Use physical hop boundaries and stereo spectral errors."""
    err = error[..., START:END].double()
    windows = one_second(err)
    err_power = power(windows)
    active = truth_power > 2 * SR * 1e-5
    score = (10 * torch.log10((truth_power + 1e-12) / (err_power + 1e-12))).clamp(-60, 60)
    diff = err.diff(dim=-1)
    boundary = power(diff[..., HOP-1::HOP])
    interior = power(diff) - boundary
    taper = torch.hann_window(SR, dtype=torch.float64, device=err.device)
    fft = torch.fft.rfft(windows[:, 1] * taper)
    energy = fft.abs().square().sum((1, 2))
    bands = torch.stack([energy[..., a:b].sum(-1) for a, b in BANDS], 1) / (SR * taper.square().sum())
    return torch.cat(((score * active).sum(-1), (err_power * ~active).sum(-1),
                      boundary, interior, bands), dim=1)


def stats(values, groups):
    """Each artist contributes once. Strata have equal weight."""
    pairs = [(v, g) for v, g in zip(values, groups, strict=True) if v is not None]
    if not pairs:
        return dict(mean=None, lower=None, upper=None, wins=0, n=0, worst=None)
    rng = np.random.default_rng(SEED)
    by_group = defaultdict(list)
    for value, g in pairs:
        by_group[g].append(value)
    x = np.array([v for v, g in pairs], dtype=np.float64)
    if not np.isfinite(x).all():
        raise ArithmeticError("Nonfinite metric")
    if set(by_group) != set(groups):
        return dict(mean=None, lower=None, upper=None, wins=int((x > 0).sum()), n=len(x), worst=float(x.min()))
    means = [float(np.mean(by_group[g])) for g in sorted(by_group)]
    draws = [rng.choice(by_group[g], (20000, len(by_group[g])), replace=True).mean(1)
             for g in sorted(by_group)]
    low, high = np.quantile(np.mean(draws, 0), (.025, .975))
    return dict(mean=float(np.mean(means)), lower=float(low), upper=float(high), wins=int((x > 0).sum()),
                n=len(x), worst=float(x.min()))


def gains(row, name, base):
    """Compute natural and solo/mute results over all scored clips for one artist."""
    out = {}
    for kind, sample in row["views"].items():
        mass = sample["mix_energy"]
        roles = ROLES if kind == "natural" else (kind.split("_")[0],)
        for role in roles:
            j = ROLES.index(role)
            active = sample["target_energy"][j] >= 1e-5 * mass
            eligible = mass > 1e-8 and (kind.endswith("_absent") or active)
            floor = max(1e-24, 1e-8 * mass)
            after, before = (sample["errors"][k][j] for k in (name, base))
            out[role if kind == "natural" else kind] = (
                float(10 * np.log10((before + floor) / (after + floor))) if eligible else None)
    out["four_stems"] = (sum(out[s] for s in ROLES) / 4 if all(out[s] is not None for s in ROLES) else None)
    natural = row["views"]["natural"]
    a, b = (np.asarray(natural["details"][k]) for k in (name, base))
    count = natural["active"]
    for i, role in enumerate(ROLES):
        out["active_" + role] = float((a[i] - b[i]) / count[i]) if count[i] else None
    out["active_average"] = (sum(out["active_" + s] for s in ROLES) / 4 if min(count) else None)
    for key, i in (("bass_boundary", 9), ("bass_interior", 13), ("bass_low", 16),
                   ("bass_mid", 17), ("bass_high", 18)):
        out[key] = float(10 * np.log10(b[i] / a[i])) if a[i] > 0 and b[i] > 0 else None
    return out


def compare(rows, name, base):
    cases = [gains(row, name, base) for row in rows]
    groups = [r["item"]["root"] for r in rows]
    out = {key: stats([case[key] for case in cases], groups) for key in cases[0]}
    quiet = {}
    for j, role in enumerate(ROLES):
        before, after = (sum(r["views"]["natural"]["details"][k][4+j] for r in rows) for k in (base, name))
        n = sum(r["views"]["natural"]["total_windows"] - r["views"]["natural"]["active"][j] for r in rows)
        quiet[role] = dict(windows=n, pooled_db=float(10 * np.log10(before/after)) if before > 0 and after > 0 else None)
    out["quiet"] = quiet
    out["artist_deltas"] = [r["four_stems"] for r in cases]
    return out


def screen(table):
    primary = table["four_stems"]
    return (primary["n"] >= 16 and primary["mean"] is not None and primary["mean"] >= .05
            and primary["lower"] > 0 and all(table[k]["mean"] is not None and table[k]["mean"] >= 0
                                             for k in ("drums", "bass", "other"))
            and table["vocals"]["mean"] == 0)
