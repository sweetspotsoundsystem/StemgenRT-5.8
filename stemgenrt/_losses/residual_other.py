"""Ordinary-mixture supervision through the deployed residual Other."""
from __future__ import annotations

import math
import re

import torch

from ..checkpoint import load_model
from ..model import render_scored_context
from .release_margin import METRICS, _energy, _level, _ratio


MIXTURE_POWER_FLOOR = 1e-6
WINDOW_SDR_VERSION = "bass-residual-other-window-sdr-v1"


def validate_weights(weight, sdr_weight):
    for value in (weight, sdr_weight):
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("Residual Other weights must be finite and nonnegative")


def validate_recipe(weight, hashes, *, sdr_weight=0., target_source="bass"):
    validate_weights(weight, sdr_weight)
    if not (weight or sdr_weight) and hashes is None:
        return
    peer_names = {"bass":{"drums","vocals"}, "vocals":{"drums","bass"}}
    if (not (weight or sdr_weight) or target_source not in peer_names
            or not isinstance(hashes, dict) or set(hashes) != peer_names[target_source]
            or any(not isinstance(v, str) or not re.fullmatch(r"[0-9a-f]{64}", v) for v in hashes.values())):
        raise ValueError("Residual Other supervision requires a positive weight and the matching frozen peer SHA-256 digests")


def specification(weight, hashes, *, sdr_weight=0., target_source="bass"):
    validate_recipe(weight, hashes, sdr_weight=sdr_weight, target_source=target_source)
    result = {"version": "bass-residual-other-v1", "weight": weight, "peer_checkpoint_sha256": hashes,
              "role": "ema", "mixture_power_floor": MIXTURE_POWER_FLOOR}
    if sdr_weight:
        result.update(version=WINDOW_SDR_VERSION, sdr_weight=sdr_weight, window_samples=METRICS.window_samples,
                      hop_samples=METRICS.hop_samples, activity_dbfs=METRICS.activity_dbfs, epsilon=METRICS.epsilon,
                      ratio_db_limits=[METRICS.db_floor, METRICS.db_ceiling],
                      sdr_reduction="Negative mean of eligible crop means over complete active stereo windows")
    if target_source == "vocals":
        result.pop("peer_checkpoint_sha256")
        result.update(version="vocal-physical-other-window-sdr-v1" if sdr_weight else "vocal-physical-other-mse-v1",
                      role="frozen_inference_state", peer_state_sha256=hashes)
    return result


def _physical_other(bass, drums, vocals, mixture, reference):
    if (bass.ndim != 3 or bass.shape[1] != 2 or any(
            t.shape != bass.shape or t.device != bass.device or t.requires_grad
            for t in (drums, vocals, mixture, reference))):
        raise ValueError("Require aligned stereo bass and detached peers, mix and Other reference")
    return mixture - ((drums + bass) + vocals)


def _normalized_error(other, mixture, reference):
    error_power = (other - reference).square().mean(dim=(1, 2))
    mixture_power = mixture.square().mean(dim=(1, 2)).clamp_min(MIXTURE_POWER_FLOOR)
    return (error_power / mixture_power).mean()


def normalized_other_error(bass, drums, vocals, mixture, reference):
    """Mean of per-crop stereo errors, normalized by that scored mix's power."""
    return _normalized_error(_physical_other(bass, drums, vocals, mixture, reference), mixture, reference)


def windowed_other_sdr_loss(other, reference):
    """Negative bounded SDR in dB, equally weighting crops with active reference windows."""
    if (other.ndim != 3 or other.shape[1] != 2 or other.shape[-1] < METRICS.window_samples
            or reference.shape != other.shape or reference.device != other.device or reference.requires_grad
            or reference.dtype != torch.float32 or other.dtype != torch.float32):
        raise ValueError("Require aligned stereo FP32 Other and a fixed reference with at least one full window")
    reference = reference.double()
    signal = _energy(reference)
    active = _level(signal) > METRICS.activity_dbfs
    sdr = _ratio(signal, _energy(other.double() - reference))
    counts = active.sum(dim=1)
    crop_scores = (sdr * active).sum(dim=1) / counts.clamp_min(1)
    eligible_crops = (counts > 0).sum()
    loss = -crop_scores.sum() / eligible_crops.clamp_min(1)
    return loss.float(), {"eligible_crops": int(eligible_crops), "active_windows": int(counts.sum())}


class ResidualOtherLoss:
    target_source = "bass"

    def __init__(self, weight, hashes, *, drums_checkpoint, vocals_checkpoint, device, sdr_weight=0.):
        self.specification = specification(weight, hashes, sdr_weight=sdr_weight)
        if not (weight or sdr_weight) or drums_checkpoint is None or vocals_checkpoint is None:
            raise ValueError("Supply both frozen peer checkpoints for residual Other supervision")
        self.weight = float(weight)
        self.sdr_weight = float(sdr_weight)
        self.peers = []
        for name, path in (("drums", drums_checkpoint), ("vocals", vocals_checkpoint)):
            model = load_model(path, expected_sha256=hashes[name], role="ema", device=device)
            if tuple(model.architecture_metadata["source_order"]) != (name,):
                raise ValueError("Wrong source in frozen " + name + " checkpoint")
            self.peers.append(model.eval().requires_grad_(False))

    def _prediction(self, bass, mixture, reference, *, warmup_samples, microbatch):
        # Render the same augmented history and flush for both frozen peers.
        with torch.no_grad():
            drums, vocals = [
                torch.cat([render_scored_context(peer, part, warmup_samples=warmup_samples,
                                                 carry_state=True).deployed[:, 0]
                           for part in mixture.split(microbatch)])
                for peer in self.peers
            ]
        return _physical_other(bass, drums, vocals, mixture[..., warmup_samples:], reference)

    def __call__(self, bass, mixture, reference, *, warmup_samples, microbatch):
        other = self._prediction(bass, mixture, reference, warmup_samples=warmup_samples, microbatch=microbatch)
        return _normalized_error(other, mixture[..., warmup_samples:], reference)

    def windowed_terms(self, bass, mixture, reference, *, warmup_samples, microbatch):
        other = self._prediction(bass, mixture, reference, warmup_samples=warmup_samples, microbatch=microbatch)
        sdr, counts = windowed_other_sdr_loss(other, reference)
        return _normalized_error(other, mixture[..., warmup_samples:], reference), sdr, counts


class VocalResidualOtherLoss(ResidualOtherLoss):
    """Backpropagate physical Other through Vocals with authenticated, frozen Drums and filtered Bass."""
    target_source = "vocals"

    def __init__(self, weight, hashes, *, peers_file, device, sdr_weight=0.):
        from .. import checkpoint
        from ..bass_agreement import load_gate
        from ..bass_agreement_training import children
        from ..filtered_bass import FilteredBassSeparator
        from ..peer_readout_training import read

        self.specification = specification(weight, hashes, sdr_weight=sdr_weight, target_source=self.target_source)
        self.weight, self.sdr_weight = float(weight), float(sdr_weight)
        p = read(peers_file)
        release, parent = children(p, "cpu")
        gate = load_gate(p["filter"]["path"], p["filter"]["sha256"], "conditional", p["child_state_sha256"])
        self.drums = release["drums"].eval().requires_grad_(False)
        self.bass = FilteredBassSeparator(parent, gate).eval().requires_grad_(False)
        if hashes != {k:checkpoint.state_sha256(m.state_dict()) for k,m in (("drums",self.drums),("bass",self.bass))}:
            raise ValueError("The physical vocal loss requires the registered Drums and filtered Bass states")
        self.drums.to(device)
        self.bass.to(device)

    def _prediction(self, vocals, mixture, reference, *, warmup_samples, microbatch):
        from torch.nn import functional as F
        if (vocals.ndim != 3 or vocals.shape[1] != 2 or vocals.shape != reference.shape
                or reference.requires_grad or mixture.requires_grad or mixture.shape != (*vocals.shape[:2],vocals.shape[-1]+warmup_samples)
                or mixture.device != vocals.device or reference.device != vocals.device):
            raise ValueError("Require aligned stereo Vocals, mixture and detached Other reference")
        fixed = []
        with torch.no_grad():
            for part in mixture.split(microbatch):
                drums = render_scored_context(self.drums, part, warmup_samples=warmup_samples, carry_state=True).deployed[:,0]
                bass = self.bass.render(F.pad(part,(0,128)))
                start = warmup_samples + 128
                if not torch.equal(bass.delayed_mixture[...,start:],part[...,warmup_samples:]):
                    raise ValueError("Filtered Bass lost physical alignment during Vocal training")
                fixed.append(drums + bass.deployed[:,0,:,start:])
        return mixture[...,warmup_samples:] - (torch.cat(fixed) + vocals)
