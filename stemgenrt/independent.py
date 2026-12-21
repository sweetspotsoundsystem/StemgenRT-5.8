"""Evaluate three independent stems with one physical residual Other.

Each specialist owns its causal state. An optional fitted Bass output correction
uses the physical input and the Bass estimate from the same hop.
"""
from typing import NamedTuple

import torch
from torch import nn

from ._model.dsp import require
from .bass_agreement import BassAgreementGate
from .bounded_readout import BoundedReadout
from .context_readout import ContextReadout, HISTORY
from .spectral_readout import SpectralReadout
from .spectral_confidence import SpectralConfidence, MEMORY_WIDTHS
from .model import ModelOutput

SOURCE_ORDER = ("drums", "bass", "vocals", "other")


class IndependentState(NamedTuple):
    drums: object
    bass: object
    vocals: object


class SpectralIndependentState(NamedTuple):
    drums: object
    bass: object
    vocals: object
    readout: tuple


class IndependentStems(nn.Module):
    hop_samples = 128
    graph_alignment_samples = 128
    flush_hops = 1

    def __init__(self, *, drums, bass, vocals, bass_gate=None, bounded_readout=None, context_readout=None, spectral_readout=None, spectral_confidence=None):
        super().__init__()
        children = (drums, bass, vocals)
        require(len({id(m) for m in children}) == 3, "Require three independent models")
        parameter_ids = [set(map(id, m.parameters())) for m in children]
        require(not any(parameter_ids[i] & parameter_ids[j] for i in range(3) for j in range(i)),
                "Independent models must not share parameters")
        for source, model in zip(SOURCE_ORDER[:3], children):
            info = model.architecture_metadata
            require(tuple(info["source_order"]) == (source,), "Each model must emit exactly its named source")
            require(info["hop_samples"] == info["graph_alignment_samples"] == 128
                    and info["sample_rate"] == 44100 and info["flush_hops"] == 1,
                    "Independent models must have the same physical alignment")
            require(not any(module.training for module in model.modules()), "Evaluate frozen models in eval mode")
        require(bass_gate is None or type(bass_gate) is BassAgreementGate, "Invalid optional Bass agreement gate")
        require(bounded_readout is None or type(bounded_readout) is BoundedReadout, "Invalid bounded output readout")
        if context_readout is not None:
            require(type(context_readout) is ContextReadout and bounded_readout is None, "Require one output readout")
            require(vocals.history_samples >= HISTORY+128, "Require six preceding aligned mixture hops")
        if spectral_readout is not None:
            require(type(spectral_readout) is SpectralReadout and context_readout is None and bounded_readout is None,
                    "Require one shared spectral readout")
        if spectral_confidence is not None:
            require(type(spectral_confidence) is SpectralConfidence and spectral_readout is not None and spectral_readout.arm == "gain",
                    "Confidence needs the trained real-gain spectral readout")
            require(tuple(m.architecture_metadata["global_width"] for m in children) == MEMORY_WIDTHS,
                    "Confidence requires the registered specialist memory widths")
        self.spectral_confidence = spectral_confidence
        self.spectral_readout = spectral_readout
        self.context_readout = context_readout
        self.bounded_readout = bounded_readout
        self.bass_gate = bass_gate
        self.drums, self.bass, self.vocals = children
        self.register_buffer("output_source_scales", torch.ones(4))
        self.eval().requires_grad_(False)

    @property
    def architecture_metadata(self):
        result = {"version": "independent-dbv-physical-residual-other-v1", "source_order": list(SOURCE_ORDER),
                "hop_samples": 128, "graph_alignment_samples": 128, "sample_rate": 44100,
                "flush_hops": 1, "intended_total_latency_samples": 256,
                "models": {name: getattr(self, name).architecture_metadata for name in SOURCE_ORDER[:3]},
                "native_host_qualified": False, "output_policy": "independent DBV; Other is mixture minus DBV"}

        if self.bass_gate is not None:
            result.update(version="independent-dbv-bass-agreement-gate-v1", bass_agreement=self.bass_gate.specification())
        if self.bounded_readout is not None:
            result.update(version="independent-bounded-bass-vocal-v1", bounded_readout=self.bounded_readout.specification())
        if self.context_readout is not None:
            result.update(version="independent-context-bass-vocal-v1",context_readout=self.context_readout.specification())
        if self.spectral_readout is not None:
            result.update(version="independent-protected-source-spectra-v1", spectral_readout=self.spectral_readout.specification())
        if self.spectral_confidence is not None:
            result.update(version="independent-spectral-confidence-v1", spectral_confidence=self.spectral_confidence.specification())
        return result

    def initial_state(self, batch_size, *, device=None):
        children = tuple(getattr(self, name).initial_state(batch_size, device=device) for name in SOURCE_ORDER[:3])
        if self.spectral_readout is not None:
            return SpectralIndependentState(*children, (self.spectral_readout.initial_history(batch_size, device=device),))
        return IndependentState(*children)

    def render(self, audio, state=None):
        state = self.initial_state(audio.shape[0], device=audio.device) if state is None else state
        state_type = IndependentState if self.spectral_readout is None else SpectralIndependentState
        require(type(state) is state_type, "Wrong independent model state")
        if self.spectral_confidence is None:
            results = [getattr(self, name).render(audio, child_state) for name, child_state in zip(SOURCE_ORDER[:3], state)]
        else:
            rendered = [getattr(self,name).render(audio,child_state,return_memory=True)
                        for name,child_state in zip(SOURCE_ORDER[:3],state)]
            results = [out for out,_ in rendered]
            memory = torch.cat([seq for _,seq in rendered],dim=-1)
        physical = results[0].delayed_mixture
        require(all(torch.equal(result.delayed_mixture, physical) for result in results[1:]),
                "Independent models disagree on physical mixture coordinates")
        drums, bass, vocals = (r.deployed[:, 0] for r in results)
        if self.bass_gate is not None:
            bass = self.bass_gate(physical, bass)
        if self.bounded_readout is not None:
            bass, vocals = self.bounded_readout(physical, drums, bass, vocals)
        if self.context_readout is not None:
            history=state.vocals.audio_history[..., -(HISTORY+128):-128]
            bass,vocals=self.context_readout(physical,drums,bass,vocals,history)
        children = tuple(r.state for r in results)
        if self.spectral_readout is not None:
            history, = state.readout
            fb, fv, updated = self.spectral_readout(physical, drums, bass, vocals, history)
            if self.spectral_confidence is not None:
                fb, fv = self.spectral_confidence(physical, drums, bass, vocals, fb, fv, memory)
            bass, vocals = fb, fv
            next_state = SpectralIndependentState(*children, (updated,))
        else:
            next_state = IndependentState(*children)
        other = physical - ((drums + bass) + vocals)
        estimates = torch.stack((drums, bass, vocals, other), 1)
        return ModelOutput(estimates, estimates, estimates, torch.zeros_like(estimates), physical,
                           next_state, estimates)

    def compute_budget(self):
        children = {name: getattr(self, name).compute_budget() for name in SOURCE_ORDER[:3]}
        result = {"models": children,
                **{key: sum(row[key] for row in children.values()) for key in
                   ("parameters", "dense_macs_per_hop", "dense_macs_per_second", "persistent_state_bytes_fp32")},
                "excludes": ["FFT", "normalization", "pointwise operations", "copies", "bias additions"],
                "measured_runtime": False}
        if self.bounded_readout is not None:
            result["parameters"] += self.bounded_readout.coefficients.numel()
            result["bounded_readout_additional_states"] = 0
            result["bounded_readout_pointwise_cost_measured"] = False
        if self.context_readout is not None:
            result["parameters"] += sum(p.numel() for p in self.context_readout.parameters())
            result["context_readout_additional_states"] = 0
            result["context_readout_runtime_measured"] = False
        if self.spectral_readout is not None:
            spec = self.spectral_readout.specification()
            macs = 513 * sum(m.in_features * m.out_features for m in self.spectral_readout.modules() if isinstance(m, nn.Linear))
            result["parameters"] += spec["parameters"]
            result["dense_macs_per_hop"] += macs
            result["dense_macs_per_second"] += macs * 44100 / 128
            result["persistent_state_bytes_fp32"] += self.spectral_readout.initial_history(1).numel() * 4
            result["spectral_readout_additional_states"] = 1
        if self.spectral_confidence is not None:
            macs = sum(m.in_features*m.out_features for m in self.spectral_confidence.modules() if isinstance(m,nn.Linear))
            result["parameters"] += self.spectral_confidence.specification()["parameters"]
            result["dense_macs_per_hop"] += macs
            result["dense_macs_per_second"] += macs*44100/128
        if self.bass_gate is not None:
            result["gate_coefficients"] = self.bass_gate.coefficients.numel()
            result["gate_additional_recurrent_state"] = 0
        return result
