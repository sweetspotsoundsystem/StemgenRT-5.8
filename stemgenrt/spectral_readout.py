"""Causal harmonic features and learned complex mixing of the four estimated source spectra."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from . import bass_mask_pilot as paired, bounded_readout as bounds, checkpoint

FFT_SIZE = 1024
HOP = 128
HISTORY = FFT_SIZE - HOP
BINS = FFT_SIZE // 2 + 1
FEATURES = 31
STEPS = 1152
LR = .001
RECIPE = paired.PairedHeadRecipe("protected-source-spectra-v1", ("gain", "phase"), ("spectral_residual",))


class SpectralReadout(nn.Module):
    def __init__(self, arm, *, device=None):
        super().__init__()
        if arm not in RECIPE.arms:
            raise ValueError("Unknown spectral readout arm")
        self.arm = arm
        self.hidden = nn.Sequential(nn.Linear(FEATURES, 32, device=device), nn.SiLU(),
                                    nn.Linear(32, 32, device=device), nn.SiLU())
        self.decoder = nn.Linear(32, 16, device=device)
        nn.init.zeros_(self.decoder.weight)
        nn.init.zeros_(self.decoder.bias)
        window = torch.ones(FFT_SIZE)
        angles = torch.arange(1, HISTORY + 1, dtype=torch.float64) * (math.pi / HISTORY)
        window[:HISTORY] = (.5 - .5 * angles.cos()).float()
        self.register_buffer("window", window.to(device))
        self.register_buffer("taper", bounds.boundary_taper().to(device))
        bins = torch.arange(BINS)
        for name, indices in (("half_bin", (bins + 1) // 2), ("double_bin", 2 * bins), ("triple_bin", 3 * bins)):
            self.register_buffer(name, indices.clamp_max(BINS).to(device), persistent=False)
        self.register_buffer("frequency", (bins.float() / (BINS - 1)).to(device))
        self.register_buffer("log_frequency", (bins.float().log1p() / math.log(BINS)).to(device))
        valid = torch.ones(BINS)
        valid[0] = valid[-1] = 0
        self.register_buffer("imaginary_bin", valid.to(device))
        self.provenance = {}

    def initial_history(self, batch, *, device=None):
        return self.window.new_zeros((batch, 4, 2, HISTORY), device=device)

    def spectra(self, frames, *, exporting=False):
        windowed = frames * self.window
        if exporting:
            from ._export.fp32 import _RFFT1024
            packed = _RFFT1024.apply(windowed.reshape(-1, FFT_SIZE))
            return packed.reshape(*frames.shape[:-1], BINS, 2)
        return torch.view_as_real(torch.fft.rfft(windowed, n=FFT_SIZE))

    @staticmethod
    def carriers(spectra):
        mix, drums, bass, vocals = spectra.unbind(1)
        other = mix - ((drums + bass) + vocals)
        return torch.stack((drums, bass, vocals, other), dim=1)

    def features(self, mix, carriers):
        # Spectra use separate real/imaginary components so native and ONNX use identical features.
        power = carriers.square().sum((2, 5))
        mixture_power = mix.square().sum((1, 4))
        total = power.sum(1, keepdim=True)
        share = power / total.clamp_min(1e-12)
        denominator = (power * mixture_power[:, None]).clamp_min(1e-20).sqrt()
        real = (carriers * mix[:, None]).sum((2, 5)) / denominator
        imag = (carriers[..., 1] * mix[:, None, ..., 0] - carriers[..., 0] * mix[:, None, ..., 1]).sum(2) / denominator
        padded = F.pad(share, (0, 1))
        harmonic = [padded.index_select(-1, i) for i in (self.half_bin, self.double_bin, self.triple_bin)]
        level = torch.log1p(total / total.mean(-1, keepdim=True).clamp_min(1e-12)) / 4
        frequency = torch.ones_like(level) * self.frequency
        log_frequency = torch.ones_like(level) * self.log_frequency
        features = torch.cat((share, torch.log1p(15 * share) / math.log(16), real.clamp(-1, 1),
                              imag.clamp(-1, 1), *harmonic, level, frequency, log_frequency), dim=1)
        return features.permute(0, 2, 3, 1)

    def spectral_change(self, features, carriers):
        # Per frequency and emitted hop, choose stereo-shared gains for every source-to-target path.
        coeff = .75 * self.decoder(self.hidden(features)).tanh()
        coeff = coeff.unflatten(-1, (2, 4, 2)).permute(0, 3, 4, 1, 2, 5)
        real = coeff[..., 0].unsqueeze(3)
        imag = coeff[..., 1].unsqueeze(3) if self.arm == "phase" else torch.zeros_like(real)
        x, y = carriers[:, None, ..., 0], carriers[:, None, ..., 1]
        delta_real = (real * x - imag * y).sum(2)
        delta_imag = (real * y + imag * x).sum(2) * self.imaginary_bin
        return torch.stack((delta_real, delta_imag), -1)

    def apply_change(self, frames, change, *, exporting=False):
        if exporting:
            from .band_export import _IRFFT1024
            waveform = _IRFFT1024.apply(change.reshape(-1, BINS, 2)).reshape(*change.shape[:-2], FFT_SIZE)
        else:
            waveform = torch.fft.irfft(torch.view_as_complex(change.contiguous()), n=FFT_SIZE)
        delta = waveform[..., -HOP:] * self.taper
        base = frames[:, 2:4, ..., -HOP:]
        mix = frames[:, :1, ..., -HOP:]
        norm = lambda v: v.square().sum((2, 4), keepdim=True).sqrt()
        radius = torch.minimum(bounds.SOLO_LIMIT * norm(mix - base), bounds.ABSENT_LIMIT * norm(base))
        length = delta.square().sum((2, 4), keepdim=True).clamp_min(1e-24).sqrt()
        return base + delta * torch.minimum(torch.ones_like(radius), radius / length)

    def correct_frames(self, frames, *, exporting=False):
        spectra = self.spectra(frames, exporting=exporting)
        carriers = self.carriers(spectra)
        change = self.spectral_change(self.features(spectra[:, 0], carriers), carriers)
        return self.apply_change(frames, change, exporting=exporting)

    def forward(self, mixture, drums, bass, vocals, history):
        block = torch.stack((mixture, drums, bass, vocals), dim=1)
        joined = torch.cat((history, block), dim=-1)
        frames = joined.unfold(-1, FFT_SIZE, HOP)
        outputs = torch.cat([self.correct_frames(group) for group in frames.split(64, dim=3)], dim=3)
        bass, vocals = outputs.flatten(-2).unbind(1)
        return bass, vocals, joined[..., -HISTORY:].clone()

    def export_hop(self, mixture, drums, bass, vocals, history):
        joined = torch.cat((history, torch.stack((mixture, drums, bass, vocals), dim=1)), dim=-1)
        outputs = self.correct_frames(joined.unsqueeze(3), exporting=True)
        bass, vocals = outputs.flatten(-2).unbind(1)
        return bass, vocals, joined[..., -HISTORY:]

    def specification(self):
        return {"schema": RECIPE.schema, "arm": self.arm, "additional_states": 1,
                "history_shape": [1, 4, 2, HISTORY], "fft_size": FFT_SIZE, "hop_samples": HOP,
                "parameters": sum(t.numel() for t in self.parameters()),
                "solo_error_budget_db": .08, "absent_level_budget_db": .20,
                "coefficient_sha256": checkpoint.state_sha256(parameters(self)), "training": self.provenance}


def parameters(model):
    return dict(model.named_parameters())


def deploy(path, digest, arm, peers):
    if checkpoint.file_sha256(path) != digest or arm not in RECIPE.arms:
        raise ValueError("The spectral readout needs a registered checkpoint and arm")
    saved = paired.validated_payload(torch.load(path, map_location="cpu", weights_only=True),
                                    recipe=RECIPE, learning_rate=LR)
    if (saved["step"] != STEPS or saved["steps"] != STEPS or saved["parents"] != peers
            or set(peers) != {"drums", "bass", "vocals"} or len(saved["rng"]["cuda"]) != 1
            or any(r.get("training_device") != "cuda:0" for r in saved["history"])):
        raise ValueError("Require both completed CUDA fits and their three matching parent models")
    model = SpectralReadout(arm).eval().requires_grad_(False)
    paired.apply_heads(model, saved["arms"][arm]["parameters"], parameters=parameters)
    model.provenance = {"plan_sha256": saved["plan_sha256"], "checkpoint_sha256": digest,
                        "updates": STEPS, "parents": dict(peers)}
    return model
