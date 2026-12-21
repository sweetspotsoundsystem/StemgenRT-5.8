"""A causal, bandwidth-limited correction around a frozen Bass specialist."""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from ._model.dsp import require
from .bass_agreement import BassAgreementGate, basis
from .model import ModelOutput
from .specialist import SpecialistSeparator

TAPS = 64
POLE_HZ = 1500.
SAMPLE_RATE = 44100
EXTRA_NAMES = ("readout_gain", "readout_fir_history")
EXTRA_SHAPES = ((1, 1), (1, 2, TAPS - 1))


def filter_impulse():
    pole = math.exp(-2 * math.pi * POLE_HZ / SAMPLE_RATE)
    taps = [(j + 1) * (j + 2) * .5 * (1 - pole) ** 3 * pole ** j for j in range(TAPS)]
    total = sum(taps)
    return torch.tensor([v / total for v in taps], dtype=torch.float32)


class BandLimitedCorrection(nn.Module):
    def __init__(self, trained_gate):
        super().__init__()
        require(type(trained_gate) is BassAgreementGate, "Supply a fitted Bass agreement gate")
        self.register_buffer("coefficients", trained_gate.coefficients.detach().clone())
        self.register_buffer("kernel", filter_impulse().flip(0).reshape(1, 1, TAPS))
        self.register_buffer("transition", .5 * (1 - torch.cos(torch.arange(128, dtype=torch.float32) * (math.pi / 127))))

    def initial_state(self, batch_size, device):
        return (torch.zeros(batch_size, 1, dtype=torch.float32, device=device),
                torch.zeros(batch_size, 2, TAPS - 1, dtype=torch.float32, device=device))

    def variants(self, mixture, bass, previous_gain, history):
        batch = mixture.shape[0]
        gain = (basis(mixture, bass) * self.coefficients).sum(-1)
        left = torch.cat((previous_gain, gain[:, :-1]), 1)
        envelope = left[..., None] + (gain - left)[..., None] * self.transition
        correction = (envelope[:, None] * (mixture - bass).reshape(batch, 2, -1, 128)).reshape_as(bass)
        joined = torch.cat((history, correction), -1)
        low = F.conv1d(joined.reshape(batch * 2, 1, -1), self.kernel).reshape_as(bass)
        return bass + low, bass + correction, gain[:, -1:], joined[..., -(TAPS - 1):]

    def forward(self, mixture, bass, previous_gain, history):
        filtered, _, last, tail = self.variants(mixture, bass, previous_gain, history)
        return filtered, last, tail

    def specification(self):
        return {"version": "crossfaded-three-pole-fir-bass-correction-v1", "taps": TAPS, "pole_hz": POLE_HZ,
                "sample_rate": SAMPLE_RATE, "transition_samples": 128,
                "coefficients": self.coefficients.detach().cpu().tolist(), "extra_states": list(EXTRA_NAMES)}


class FilteredBassSeparator(nn.Module):
    """A Bass child with its original state followed by previous gain and stereo FIR history."""
    sources = ("bass",)
    hop_samples = graph_alignment_samples = 128
    flush_hops = 1

    def __init__(self, bass, trained_gate):
        super().__init__()
        require(type(bass) is SpecialistSeparator and bass.sources == self.sources and
                not any(m.training for m in bass.modules()), "Supply a frozen Bass specialist in evaluation mode")
        self.base = bass
        self.correction = BandLimitedCorrection(trained_gate).to(bass.analysis_window.device)
        self.eval().requires_grad_(False)

    @property
    def provenance(self):
        return {**self.base.provenance, "output_correction": self.correction.specification()}

    @property
    def architecture_metadata(self):
        info = copy.deepcopy(self.base.architecture_metadata)
        info.update(base_version=info["version"], version="filtered-mixture-agreement-bass-v1",
                    state_names=list(self.base.state_names) + list(EXTRA_NAMES),
                    output_policy="Bass specialist with a causal bandwidth-limited mixture correction",
                    output_correction=self.correction.specification())
        return info

    def initial_state(self, batch_size, *, device=None):
        state = self.base.initial_state(batch_size, device=device)
        return (*state, *self.correction.initial_state(batch_size, state[0].device))

    def render(self, audio, state=None, *, return_memory=False):
        state = self.initial_state(audio.shape[0], device=audio.device) if state is None else state
        require(isinstance(state, tuple) and len(state) == len(self.base.state_names) + 2,
                "Incorrect filtered Bass state inventory")
        gain, history = state[-2:]
        require(gain.shape == (audio.shape[0], 1) and history.shape == (audio.shape[0], 2, TAPS - 1) and
                all(t.dtype == audio.dtype and t.device == audio.device for t in (gain, history)),
                "Incorrect filtered Bass gain or correction history")
        raw = self.base.render(audio, self.base.state_type(*state[:-2]), return_memory=return_memory)
        if return_memory:
            raw, memory = raw
        bass, next_gain, next_history = self.correction(raw.delayed_mixture, raw.deployed[:, 0], gain, history)
        output = bass[:, None]
        out = ModelOutput(output, output, raw.spectral, raw.waveform, raw.delayed_mixture,
                          (*raw.state, next_gain, next_history), raw.native_raw)
        return (out, memory) if return_memory else out

    def compute_budget(self):
        budget = dict(self.base.compute_budget())
        budget["dense_macs_per_hop"] += 2 * 128 * TAPS
        budget["dense_macs_per_second"] = budget["dense_macs_per_hop"] * SAMPLE_RATE / 128
        extra = 1 + 2 * (TAPS - 1)
        budget["persistent_state_elements"] += extra
        budget["persistent_state_bytes_fp32"] += 4 * extra
        budget["correction_coefficients"] = self.correction.coefficients.numel()
        return budget
