import json
from pathlib import Path

import numpy as np
import pytest
import torch

from stemgenrt import bass_agreement as method, checkpoint
from stemgenrt.bass_agreement_training import moments, predictions
from stemgenrt.banded import BandSeparator
from stemgenrt.independent import IndependentStems
from stemgenrt.independent_export import export_fp32
from stemgenrt.partition_independent import partition_model
from stemgenrt.specialist import SpecialistSeparator


def test_gate_uses_only_the_emitted_hop_and_both_stereo_channels():
    torch.manual_seed(11)
    mix = torch.randn(2, 2, 128 * 4)
    fractions = torch.tensor([.1, .85, .98, .999]).repeat_interleave(128)
    bass = mix * fractions
    gate = method.BassAgreementGate([0, .1, .15, .15, .1])
    y = gate(mix, bass)
    chunks = [gate(m, b) for m, b in zip(mix.split(128, -1), bass.split(128, -1), strict=True)]
    assert torch.equal(y, torch.cat(chunks, -1))
    assert torch.equal(y[..., :128], bass[..., :128])
    error_ratio = ((mix - y).reshape(2, 2, 4, 128).square().sum((1, 3)) /
                   (mix - bass).reshape(2, 2, 4, 128).square().sum((1, 3)))
    assert torch.all(error_ratio[:, 1:] < error_ratio[:, :-1])
    assert torch.allclose(error_ratio[:, -1], torch.full((2,), .25), atol=2e-5)
    assert torch.count_nonzero(gate(torch.zeros_like(mix), torch.zeros_like(mix))) == 0
    with pytest.raises(ValueError):
        method.BassAgreementGate([0, .3, .3, 0, 0])


def test_normal_equations_match_real_physical_errors_and_simplex_optimum(tmp_path):
    torch.manual_seed(27)
    audio = torch.randn(4, 2, 128 * 5)
    base = audio * torch.linspace(.1, .999, 5).repeat_interleave(128)
    drums, vocals = torch.randn(2, 2, 640), torch.randn(2, 2, 640)
    initial = predictions(base, audio, drums, vocals)
    truth = .9 * initial + .1 * torch.randn_like(initial)
    gram, cross, error, _ = moments(audio, base, initial, truth)
    c = np.array([0., .14, .03, .05, .12])
    corrected = method.BassAgreementGate(c)(audio, base)
    actual = (predictions(corrected, audio, drums, vocals).double() - truth.double()).square().sum((1, 2)).numpy()
    expected = error + 2 * cross @ c + np.einsum("j,ijk,k->i", c, gram, c)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=2e-6)
    gram = np.eye(5)
    linear = -np.array([.7, .37, .21, -.04, -.08])
    conditional, _ = method.constrained_fit(gram, linear, scalar=False)
    scalar, _ = method.constrained_fit(gram, linear, scalar=True)
    assert sum(conditional) == pytest.approx(.5) and conditional[1] - conditional[2] == pytest.approx(.16/1.001)
    assert scalar == pytest.approx([.5, 0., 0., 0., 0.])
    states = {k: c*64 for k,c in zip(("drums","bass","vocals"), "abc", strict=True)}
    receipt = tmp_path/"weights.json"
    receipt.write_text(json.dumps({"schema":method.SCHEMA,"child_state_sha256":states,
                                   "coefficients":{"conditional":conditional,"scalar":scalar}}))
    model = method.load_gate(receipt, checkpoint.file_sha256(receipt), "conditional", states)
    np.testing.assert_allclose(model.coefficients.numpy(), conditional, rtol=1e-6)
    with pytest.raises(ValueError):
        method.load_gate(receipt, checkpoint.file_sha256(receipt), "conditional", states | {"bass":"d"*64})


def test_real_gated_graph_and_partition_preserve_waveforms_states_and_residual(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    torch.set_num_threads(1)
    torch.manual_seed(31)
    dims = dict(band_width=16, global_width=16, layers=1, feature_n_fft=1024)
    model = IndependentStems(drums=SpecialistSeparator(source="drums", waveform_basis=16, **dims).eval(),
              bass=SpecialistSeparator(source="bass", waveform_basis=0, **dims).eval(),
              vocals=BandSeparator(sources=("vocals",), **dims).eval(),
              bass_gate=method.BassAgreementGate([.21, .05, .06, .03, .08]))
    path = tmp_path/"combined.onnx"
    report = export_fp32(model, path)
    assert report["state_count"] == 13 and report["architecture"]["bass_agreement"] == model.bass_gate.specification()
    parts = partition_model(path, tmp_path/"parts")
    assert len(parts["branches"]) == 3
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    part = ort.InferenceSession(str(tmp_path/"parts/bass.onnx"), opts, providers=["CPUExecutionProvider"])
    contract = report["interface"]
    state = [np.zeros(shape, np.float32) for shape in contract["input_shapes"][1:]]
    grouped = contract["state_groups"]["bass"]
    start, stop = grouped["offset"], grouped["offset"] + grouped["count"]
    previous = np.zeros((1, 2, 128), np.float32)
    eager = None
    for i in range(8):
        audio = (torch.randn(1, 2, 128) * .07).numpy()
        with torch.inference_mode():
            y = model.render(torch.from_numpy(audio), eager)
        eager = y.state
        output = session.run(None, dict(zip(contract["input_names"], [audio,*state], strict=True)))
        child = part.run(None, dict(zip((v.name for v in part.get_inputs()), [audio,*state[start:stop]], strict=True)))
        np.testing.assert_allclose(child[0], output[0][:, 1:2], rtol=2e-5, atol=1e-5)
        np.testing.assert_allclose(output[0], y.deployed.numpy(), rtol=2e-5, atol=1e-5)
        np.testing.assert_array_equal(output[0][:, 3], previous - ((output[0][:, 0] + output[0][:, 1]) + output[0][:, 2]))
        for a,b in zip(output[1:], (v for group in eager for v in group), strict=True):
            np.testing.assert_allclose(a, b.numpy(), rtol=2e-5, atol=5e-5)
        state = output[1:]
        previous = audio
