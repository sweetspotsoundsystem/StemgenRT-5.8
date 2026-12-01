"""Train and fold a frequency-dependent affine correction into the existing vocal masks."""
import copy

import numpy as np
import torch
from torch.nn import functional as F

from . import checkpoint
from .banded import BandSeparator
from .peer_readout_training import read, sha
from .vocal_low_rate_repeat import ARMS as ENDPOINTS

SCHEMA = "affine-vocal-mask-calibration-v1"
EDGES = (0, 8, 16, 32, 64, 96, 160, 288, 513)
LIMITS = (.30, .20, .06)
ARMS = ("vocal_fit", "joint_fit")
CONDITIONS = ("vocals", "other", "quiet_vocals", "quiet_other", "solo_vocals", "absent_vocals")
WEIGHTS = {"vocal_fit": (.65, 0., .10, 0., .15, .10),
           "joint_fit": (.325, .325, .05, .05, .15, .10)}
RIDGE = .002
STRENGTHS = (0., .0625, .125, .25, .5, 1.)
DIM = 3 * (len(EDGES) - 1)


def check_model(model):
    if (type(model) is not BandSeparator or model.sources != ("vocals",)
            or not set(EDGES).issubset(model.backbone.edges)):
        raise ValueError("Require a single vocal network with compatible mask bands")


@torch.no_grad()
def midpoint(models):
    """Average the two authenticated, disjoint low-rate EMAs in parameter space."""
    if set(models) != set(ENDPOINTS):
        raise ValueError("Supply the original and repeated vocal endpoints")
    first, second = (models[k] for k in ENDPOINTS)
    for model in (first, second):
        check_model(model)
    if first.architecture_metadata != second.architecture_metadata:
        raise ValueError("Vocal network geometry differs")
    buffers = dict(second.named_buffers())
    if buffers.keys() != dict(first.named_buffers()).keys() or any(
            not torch.equal(value, buffers[k]) for k, value in first.named_buffers()):
        raise ValueError("Fixed vocal buffers differ")
    combined = copy.deepcopy(first).eval().requires_grad_(False)
    other = dict(second.named_parameters())
    for k, param in combined.named_parameters():
        param.copy_((param.double() + other[k].double()) * .5)
    combined.provenance = {**checkpoint._raw_provenance(combined.provenance),
                           "checkpoint_weight_role":"matched_vocal_midpoint",
                           "vocal_mask_midpoint": {k: checkpoint.state_sha256(m.state_dict()) for k, m in models.items()}}
    return combined


def coefficients(values):
    values = np.asarray(values, dtype=np.float64)
    if (values.shape != (len(EDGES) - 1, 3) or not np.isfinite(values).all()
            or (np.abs(values) > np.array(LIMITS) + 1e-12).any()):
        raise ValueError("Invalid vocal mask coefficients")
    return values


@torch.no_grad()
def fold(parent, values):
    """Apply (1 + gain + i*phase) times each complex mask plus a real mixture term."""
    check_model(parent)
    values = coefficients(values)
    model = copy.deepcopy(parent).eval().requires_grad_(False)
    for layer, (first, last, width) in zip(model.backbone.mask_heads, model.backbone.groups, strict=True):
        for local, band in enumerate(range(first, last)):
            low = model.backbone.edges[band]
            group = int(np.searchsorted(EDGES, low, side="right") - 1)
            gain, phase, mixture = map(float, values[group])
            for tensor, offset in ((layer.weight[local], 0.), (layer.bias[local], mixture)):
                pairs = tensor.double().reshape(2, width, 2, -1)
                re, im = pairs.unbind(dim=2)
                rotated = torch.stack(((1 + gain)*re - phase*im + offset, phase*re + (1 + gain)*im), dim=2)
                tensor.copy_(rotated.reshape_as(tensor))
    return model


@torch.inference_mode()
def waveform_basis(model, audio, warmup):
    """Render the waveform derivative of each fold coefficient, including physical EOF flush."""
    check_model(model)
    if audio.ndim != 3 or audio.shape[1] != 2 or audio.shape[-1] % 128 or not 0 <= warmup < audio.shape[-1]:
        raise ValueError("Supply aligned stereo contexts")
    masks = []
    def capture(_module, _inputs, output):
        masks.append(output[0])
    hook = model.backbone.register_forward_hook(capture)
    try:
        result = model.render(F.pad(audio, (0, 128)))
    finally:
        hook.remove()
    start = warmup + 128
    if len(masks) != 1 or not torch.equal(result.delayed_mixture[..., start:], audio[..., warmup:]):
        raise RuntimeError("Vocal basis lost physical sample alignment")
    frames = F.pad(audio, (896, 128)).unfold(-1, 1024, 128)
    carrier = torch.fft.rfft(frames * model.analysis_window)
    mask = torch.view_as_complex(masks[0].contiguous())[:, :, 0].permute(0, 2, 1, 3)
    estimated = carrier * mask
    tail = audio.new_zeros(audio.shape[0], 2, 128)
    waves = []
    for low, high in zip(EDGES[:-1], EDGES[1:], strict=True):
        active = torch.zeros_like(carrier)
        active[..., low:high] = estimated[..., low:high]
        for spectrum in (active, 1j * active):
            wave, _ = model.synthesis.spectral(spectrum, tail)
            waves.append(wave[..., start:])
        active[..., low:high] = carrier[..., low:high]
        wave, _ = model.synthesis.spectral(active, tail)
        waves.append(wave[..., start:])
    return result.deployed[:, 0, :, start:], torch.stack(waves, dim=1)


def solve(rows, arm):
    """Fit equal-corpus, equal-artist normalized quadratic losses with a fixed ridge."""
    if arm not in ARMS:
        raise ValueError("Unknown vocal fitting objective")
    grams = np.asarray([r["moments"] for r in rows], dtype=np.float64)
    power = np.asarray([r["input_power"] for r in rows], dtype=np.float64)
    if (grams.shape != (len(rows), len(CONDITIONS), DIM+1, DIM+1) or power.shape != grams.shape[:2]
            or not np.isfinite(grams).all() or not np.isfinite(power).all()):
        raise ValueError("Invalid vocal fitting moments")
    groups = [np.flatnonzero([r["root"] == root for r in rows]) for root in sorted({r["root"] for r in rows})]
    if len(groups) != 2 or min(map(len, groups)) < 8:
        raise ValueError("Require eight active fitting artists per corpus")
    denominator = np.maximum(np.maximum(grams[..., -1, -1], .01 * power), 1e-12)
    by_artist = np.einsum("acij,c->aij", grams / denominator[..., None, None], WEIGHTS[arm])
    moment = np.mean([by_artist[ix].mean(0) for ix in groups], axis=0)
    caps = np.tile(LIMITS, len(EDGES)-1)
    normal = moment[:-1,:-1] * caps[:, None] * caps
    rhs = moment[:-1,-1] * caps
    normalized = np.linalg.solve(normal + RIDGE*np.eye(DIM), rhs)
    direction = caps * normalized / max(1., float(np.abs(normalized).max()))
    curve = []
    for strength in STRENGTHS:
        vec = np.r_[strength*direction, -1.]
        predicted = np.einsum("i,acij,j->ac", vec, grams, vec)
        if (predicted < -1e-10).any():
            raise ValueError("Negative predicted waveform error")
        gains = 10*np.log10((grams[..., -1, -1]+1e-12)/(np.maximum(predicted, 0)+1e-12))
        mean = np.mean([gains[ix].mean(0) for ix in groups], axis=0)
        eligible = bool(mean[3] >= -.05 and mean[4] >= -.10 and -mean[5] <= .25)
        objective = float(mean[0] if arm == "vocal_fit" else mean[:2].mean())
        curve.append({"strength":strength, "mean_gain_db":mean.tolist(), "eligible":eligible, "objective":objective})
    best = max((r for r in curve if r["eligible"]), key=lambda r:(r["objective"], -r["strength"]))
    value = coefficients((best["strength"] * direction).reshape(-1, 3))
    return {"coefficients":value.tolist(), "strength":best["strength"], "fit_curve":curve}


def deploy(parent, endpoint_ids, peers, weights, digest, arm):
    """Rebuild the registered vocal endpoint from the matched trainers and calibration fit."""
    if arm not in ARMS or sha(weights) != digest:
        raise ValueError("Supply an authenticated vocal calibration and fitting objective")
    payload = read(weights)
    if (payload["schema"] != SCHEMA or payload["edges"] != list(EDGES) or payload["endpoints"] != endpoint_ids
            or payload["peers"] != peers or payload["midpoint_state_sha256"] != checkpoint.state_sha256(parent.state_dict())
            or set(payload["arms"]) != set(ARMS)):
        raise ValueError("The vocal calibration belongs to different starting or peer weights")
    fit = payload["arms"][arm]
    result = fold(parent, fit["coefficients"])
    if checkpoint.state_sha256(result.state_dict()) != fit["state_sha256"]:
        raise ValueError("Folded vocal weights differ from the training receipt")
    result.provenance = {**checkpoint._raw_provenance(result.provenance),
                         "checkpoint_weight_role":"vocal_mask_calibration", "vocal_mask_calibration":{
        "arm":arm, "fit_sha256":digest, "plan_sha256":payload["plan_sha256"], "endpoints":endpoint_ids,
        "midpoint_state_sha256":payload["midpoint_state_sha256"], "training_artists":len(payload["files"])}}
    return result
