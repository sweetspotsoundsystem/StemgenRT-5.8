import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch
from torch.nn import functional as F

from stemgenrt import bass_agreement, bass_agreement_training, checkpoint, vocal_residual_training as trial
from stemgenrt._losses import residual_other
from stemgenrt.banded import BandSeparator
from stemgenrt.filtered_bass import FilteredBassSeparator
from stemgenrt.model import render_scored_context
from stemgenrt.specialist import SpecialistSeparator
from stemgenrt.trainer import TrainingConfig


def config(arm):
    p = Path(__file__).resolve().parents[1]/"configs"/f"vocals-residual-{arm}.json"
    return json.loads(p.read_text())


def test_vocal_physical_supervision_matches_detached_peer_render_and_gradient(monkeypatch, tmp_path):
    torch.manual_seed(740)
    drums = SpecialistSeparator(source="drums", band_width=16, global_width=16, layers=1, waveform_basis=16)
    bass = SpecialistSeparator(source="bass", band_width=16, global_width=16, layers=1)
    gate = bass_agreement.BassAgreementGate([.03,.06,.08,.04,.01])
    for model in (drums, bass):
        with torch.no_grad():
            for param in model.parameters():
                if not param.count_nonzero():
                    param.normal_(0, .01)
    bass.eval().requires_grad_(False)
    filtered = FilteredBassSeparator(bass, gate)
    hashes = {k:checkpoint.state_sha256(m.state_dict()) for k,m in (("drums",drums),("bass",filtered))}
    path = tmp_path/"peer.json"
    path.write_text(json.dumps({"filter":{"path":"gate","sha256":"f"*64},"child_state_sha256":{}}))
    monkeypatch.setattr(bass_agreement_training, "children", lambda *_: ({"drums":drums}, bass))
    monkeypatch.setattr(bass_agreement, "load_gate", lambda *_: gate)
    with pytest.raises(ValueError, match="registered"):
        residual_other.VocalResidualOtherLoss(0, hashes | {"bass":"a"*64}, peers_file=path, device="cpu", sdr_weight=.2)
    loss = residual_other.VocalResidualOtherLoss(0, hashes, peers_file=path, device="cpu", sdr_weight=.2)
    mixture = torch.randn(2,2,44288)*.05
    other = torch.randn_like(mixture[...,128:])*.02
    vocals = (torch.randn_like(other)*.02).requires_grad_()
    with torch.no_grad():
        d = render_scored_context(drums, mixture, warmup_samples=128, carry_state=True).deployed[:,0]
        b = filtered.render(F.pad(mixture,(0,128))).deployed[:,0,:,256:]
    estimate = mixture[...,128:] - ((d+b)+vocals)
    error = estimate[...,:44100].double()-other[...,:44100].double()
    signal = other[...,:44100].double().square().sum((1,2))
    oracle = -(10*torch.log10((signal+1e-12)/(error.square().sum((1,2))+1e-12))).mean()
    _, value, counts = loss.windowed_terms(vocals, mixture, other, warmup_samples=128, microbatch=1)
    assert counts == {"eligible_crops":2,"active_windows":2}
    torch.testing.assert_close(value, oracle.float(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(torch.autograd.grad(value,vocals)[0], torch.autograd.grad(oracle,vocals)[0],
                               atol=1e-7, rtol=2e-5)
    assert all(not p.requires_grad for m in (loss.drums,loss.bass) for p in m.parameters())


def test_physical_and_reference_share_every_configuration_outside_objective():
    candidate, reference = (config(a) for a in trial.ARMS)
    assert TrainingConfig(**candidate).validate().uses_residual_other
    assert not TrainingConfig(**reference).validate().uses_residual_other
    assert candidate == reference | {"extra_ordinary_primary_sdr_weight":0.,
                                    "residual_peer_sha256":trial.PEERS, "residual_other_sdr_weight":.2}
    for mutation in ({"target_source":"drums"}, {"vocal_midpoint_sha256":"?"*64}, {"residual_peer_sha256":{"drums":"a"*64}}):
        with pytest.raises(ValueError):
            TrainingConfig(**(candidate | mutation)).validate()


def test_full_vocal_endpoint_authenticates_midpoint_source_arm_and_cursor(monkeypatch):
    parent = BandSeparator(sources=("vocals",), band_width=16, global_width=16, layers=1)
    parent.provenance["training_updates"] = 48000
    child = copy.deepcopy(parent)
    state_hash = checkpoint.state_sha256(parent.state_dict())
    ids = {arm:{"updates":8000, "state_sha256":v*64, "checkpoint_sha256":v*64,"parent_state_sha256":"c"*64}
           for arm,v in (("original","a"),("repeat","b"))}
    cfg = config("physical") | {"vocal_midpoint_sha256":state_hash}
    provenance = {"current_stage_vocal_midpoint":{"state_sha256":state_hash,"endpoints":ids},
                  "current_stage_residual_other":residual_other.specification(0., trial.PEERS, sdr_weight=.2, target_source="vocals")}
    checkpoint._validate_training_provenance(cfg,provenance)
    with pytest.raises(ValueError, match="midpoint"):
        checkpoint._validate_training_provenance(cfg,provenance | {"current_stage_vocal_midpoint":{}})
    child.provenance.update(**provenance, parent_training_updates=48000, training_updates=50048)
    ema = SimpleNamespace(decay=.995, updates=2048, base_state_sha256=state_hash, inference_copy=lambda m:m)
    state = SimpleNamespace(model=child, ema=ema, config=cfg, step=2048, next_sample_index=9312768,
                            data_identity={"manifest_sha256":"d"*64})
    monkeypatch.setattr(checkpoint, "load_training_checkpoint", lambda *a, **kw:state)
    args = (parent, ids, trial.PEERS, "weights", "d"*64)
    _, identity = trial.load_endpoint(*args,"physical")
    assert identity["data_range"] == [9280000,9312768] and identity["parent_updates"] == 48000
    with pytest.raises(ValueError, match="mismatched"):
        trial.load_endpoint(*args,"reference")
    state.next_sample_index -= 16
    with pytest.raises(ValueError, match="mismatched"):
        trial.load_endpoint(*args,"physical")

@pytest.mark.parametrize("use_residual", [False, True])
def test_public_export_cli_loads_the_initial_drum_checkpoint_first(tmp_path, monkeypatch, use_residual):
    script = Path(__file__).resolve().parents[1]/"scripts/export_independent_model.py"
    spec = importlib.util.spec_from_file_location("test_export_entry", script)
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)
    args = [str(script), "--output", str(tmp_path/"out"), "--expected-updates", "40000"]
    for name in ("drums","bass","vocals"):
        args += ["--"+name+"-checkpoint", name+".pt", "--"+name+"-sha256", "a"*64]
    if use_residual:
        args += ["--bass-agreement-gate","filter","f"*64,"filtered","--vocal-low-rate-repeat",
                 "original","b"*64,"repeat","c"*64,"midpoint","--vocal-residual-endpoint","endpoint","d"*64,"physical"]
    class FirstCheckpointReached(Exception):
        pass
    def first(path, digest, source, steps, *, expected_parent_updates):
        assert (path, digest, source, steps, expected_parent_updates) == (Path("drums.pt"), "a"*64, "drums", 40000, 0)
        raise FirstCheckpointReached
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(exporter, "load_endpoint", first)
    with pytest.raises(FirstCheckpointReached):
        exporter.main()
