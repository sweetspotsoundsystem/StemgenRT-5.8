"""Reference-only activity labels and paired measures on the physical sample grid."""
import hashlib
import math
from collections import defaultdict

import torch

from .phase_carrier import ARMS, HOP, ROLES

SCHEMA = "phase-carrier-probe-v1"
SEED = 2026121204
START = 90112
SCORED = 196608
END = START + SCORED
LENGTH = END + 8192
ORIGINS = ("base", "origin43", "origin85")
LABELS = ("all", "attack", "tone")
PAIRS = (("carrier", "full"), ("recrop", "full"), ("limited", "full"),
         ("taper", "limited"), ("spectral", "taper"), ("carrier", "spectral"))


def rank(*args):
    return hashlib.sha256("|".join(map(str, (SEED, *args))).encode()).hexdigest()


def select(songs, excluded, forbidden):
    """Hash-rank one unused passage per fitting artist with no signal-level selection."""
    groups = defaultdict(list)
    for item in songs:
        if item["artist"] in forbidden:
            raise ValueError("A withheld artist entered enrollment")
        key = item["id"]
        for i in range(65536, item["frames"] - LENGTH - 32768 + 1, 8192):
            if all(i >= b or i+LENGTH <= a for a,b in excluded.get(key, ())):
                groups[item["artist"]].append((rank("cut", key, i), item, i))
    if set(groups) != {r["artist"] for r in songs}:
        raise ValueError("Missing fitting artist")
    result = []
    for artist in sorted(groups):
        _, item, i = min(groups[artist], key=lambda x:x[0])
        result.append(item | {"offsets":[i]})
    return result


def labels(target):
    """The labels use references for analysis only. Each spans one fixed physical hop."""
    if target.shape != (4, 2, LENGTH):
        raise ValueError("Expected one aligned four-stem target")
    n = SCORED//HOP
    energy = target.double().square().mean(1).unflatten(-1, (-1, HOP)).mean(-1)
    patches = energy[..., START//HOP-8:].unfold(-1, 10, 1)[:, :n]
    back = patches[..., :8].mean(-1)
    now = patches[..., 8:].mean(-1)
    attack = (now >= 1.e-6) & (now > 4.*back)
    # A narrow spectral peak plus stable local energy is a proxy for a sustained tone.
    excerpt = target[..., START-8*HOP:END+7*HOP]
    tap = torch.hann_window(16*HOP, device=target.device)
    tone = torch.empty_like(attack)
    windows = excerpt.unfold(-1, 16*HOP, HOP)
    for first in range(0, n, 128):
        part = slice(first, min(first+128, n))
        power = torch.fft.rfft(windows[:, :, part] * tap).abs().square().sum(1)
        tone[:, part] = power[..., 1:].amax(-1) >= .12*power.sum(-1)
    tone &= (now >= 1.e-6) & (now >= .5*back) & (now <= 2.*back)
    return torch.stack((torch.ones_like(attack), attack, tone))


def score(mix, target, estimates):
    """Retain sufficient statistics for sample-position and target-level comparisons."""
    keep = slice(START, END)
    truth = target[..., keep]
    typ = labels(target)
    counts = typ.sum(-1)
    phases = []
    errors, jumps = {}, {}
    for key in ARMS:
        diff = (estimates[key][0, ..., keep]-truth).double()
        errors[key] = diff.square().sum((-2,-1)).tolist()
        jump = diff.diff(dim=-1).square().sum(1)
        boundary = jump[..., HOP-1::HOP].sum(-1)
        ordinary = jump.sum(-1)-boundary
        jumps[key] = torch.stack((boundary, ordinary), 1).tolist()
        if key in ORIGINS:
            sq = diff.unflatten(-1, (-1, HOP)).square().sum(1)
            phases.append(torch.einsum("ksn,snh->ksh", typ.double(), sq))
    curves = torch.stack(phases)
    # Preserve the named origin order rather than relying on arm positions in future versions.
    if tuple(k for k in ARMS if k in ORIGINS) != ORIGINS:
        raise ValueError("Origin order changed")
    for i, name in enumerate(ORIGINS):
        if not torch.allclose(curves[i, 0].sum(-1), curves.new_tensor(errors[name]), rtol=1.e-9, atol=1.e-12):
            raise ArithmeticError("Phase bins did not reproduce the total")
    summary = dict(mix=float(mix[..., keep].double().square().sum()),
                   target=truth.double().square().sum((-2, -1)).tolist(),
                   errors=errors, jumps=jumps)
    return summary, dict(error=curves.cpu().numpy(), count=counts.cpu().numpy())


def gains(row, arm):
    mass = row["mix"]
    floor = max(1.e-24, 1.e-8*mass)
    values = {}
    for j, name in enumerate(ROLES):
        eligible = mass > 1.e-8 and row["target"][j] >= 1.e-5*mass
        err0, err1 = (row["errors"][key][j] for key in ("base", arm))
        values[name] = 10*math.log10((err0+floor)/(err1+floor)) if eligible else None
        (bd0, mid0), (bd1, mid1) = (row["jumps"][key][j] for key in ("base", arm))
        valid = eligible and min(bd0, bd1, mid0, mid1) > 0
        values[name+"_boundary"] = 10*math.log10((bd0/mid0)/(bd1/mid1)) if valid else None
    values["four_stems"] = sum(values[s] for s in ROLES)/4. if all(
        values[s] is not None for s in ROLES) else None
    return values
