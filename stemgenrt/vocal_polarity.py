"""Fit and fold polarity-sensitive input weights in a single-pass vocal separator."""
import copy
import json
from pathlib import Path

import numpy as np
import torch

from . import checkpoint
from .banded import BandSeparator

SCHEMA = "vocal-polarity-encoder-v1"
STRENGTHS = (0., .25, .5, .75, 1.)
ARMS = ("fitted", "exact")


def label(strength):
    return "filtered" if strength == 0. else f"remove_{strength:g}"


@torch.no_grad()
def fold(parent, strength):
    if type(parent) is not BandSeparator or parent.sources != ("vocals",):
        raise ValueError("Require an independent banded vocal specialist")
    if type(strength) not in (int, float) or strength not in STRENGTHS:
        raise ValueError("Unknown signed-feature attenuation")
    model = copy.deepcopy(parent).eval().requires_grad_(False)
    for module, (first, last, width) in zip(model.backbone.encoders, model.backbone.groups, strict=True):
        # The native short-analysis input packs stereo, frequency, then real/imag/log magnitude.
        weights = module.weight.view(last - first, model.band_width, 2, width, 3)
        signed = weights[..., :2]
        if strength == 1.:
            signed.zero_()
        elif strength:
            signed.mul_(1. - strength)
    return model


def choose(rows, corpus_names, delta):
    active = [r for r in rows if min(r["active"]) > 0]
    groups = [[r for r in active if r["root"] == name] for name in sorted(corpus_names)]
    if len(groups) != 2 or min(map(len, groups)) < 8:
        raise ValueError("Fitting requires eight active artists from each training corpus")
    curve = []
    for strength in STRENGTHS:
        role = label(strength)
        means = [np.mean([delta(r, role, "filtered") for r in group], axis=0) for group in groups]
        mean = np.mean(means, axis=0)
        if not np.isfinite(mean).all():
            raise ValueError("Nonfinite vocal fitting measurements")
        eligible = (min(mean[:2]) >= 0. and mean[2] >= -.05 and mean[3] >= -.10
                    and mean[4] <= .25 and np.all(mean[5:7] == 0.) and max(mean[7:]) <= .10)
        curve.append({"strength": strength, "mean_db": mean.tolist(), "eligible": bool(eligible),
                      "joint_db": float(np.mean(mean[:2]))})
    selected = max((r for r in curve if r["eligible"]), key=lambda r: (r["joint_db"], -r["strength"]))
    return selected["strength"], curve


def deploy(parent, peers, path, digest, arm):
    if arm not in ARMS or checkpoint.file_sha256(path) != digest:
        raise ValueError("Unknown vocal encoder fit or deployment arm")
    fit = json.loads(Path(path).read_bytes())
    if (fit["schema"] != SCHEMA or fit["peers"] != peers or set(peers) != {"vocals", "drums", "bass"}
            or checkpoint.state_sha256(parent.state_dict()) != peers["vocals"]):
        raise ValueError("Vocal encoder fitting requires its original three specialist states")
    spec = fit["arms"][arm]
    if arm == "exact" and spec["strength"] != 1.:
        raise ValueError("An exact polarity projection removes all signed encoder inputs")
    student = fold(parent, spec["strength"])
    if checkpoint.state_sha256(student.state_dict()) != spec["state_sha256"]:
        raise ValueError("Fitted vocal encoder differs from the sealed state")
    student.provenance = {**checkpoint._raw_provenance(parent.provenance),
                          "vocal_polarity_encoder": {"arm": arm, "strength": spec["strength"],
                              "weights_sha256": digest, "plan_sha256": fit["plan_sha256"], "peers": peers}}
    return student
