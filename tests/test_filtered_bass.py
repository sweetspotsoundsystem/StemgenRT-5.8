import math

import numpy as np
import pytest
import torch

from stemgenrt.bass_agreement import BassAgreementGate, basis
from stemgenrt.banded import BandSeparator
from stemgenrt.filtered_bass import BandLimitedCorrection, FilteredBassSeparator, filter_impulse
from stemgenrt.independent import IndependentStems
from stemgenrt.independent_export import export_fp32
from stemgenrt.partition_independent import partition_model
from stemgenrt.specialist import SpecialistSeparator


def test_causal_readout_matches_independent_sample_filter_across_chunks_and_reset():
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(411)
    x = torch.randn(3, 2, 128*8, generator=rng) * .2
    ratio = torch.tensor([.4, .98, .999, .78, .18, .95, .55, .997]).repeat_interleave(128)
    b = x * ratio
    gate = BassAgreementGate([0, .2, .3, 0, 0])
    readout = BandLimitedCorrection(gate)
    start = readout.initial_state(3, "cpu")
    whole, gain, history = readout(x, b, *start)
    pieces, state = [], start
    for a,z in ((0, 128), (128, 128*4), (128*4, 128*8)):
        block, last, tail = readout(x[...,a:z], b[...,a:z], *state)
        pieces.append(block)
        state = last, tail
    torch.testing.assert_close(whole, torch.cat(pieces,-1), atol=2e-7, rtol=1e-6)
    torch.testing.assert_close(gain, state[0])
    torch.testing.assert_close(history, state[1])
    assert torch.equal(whole, readout(x,b,*start)[0]) and not torch.equal(whole, b)
    # A separate per-sample reference carries the previous gain and convolves in double precision.
    fraction = (basis(x,b)*gate.coefficients).sum(-1).numpy()
    prev = np.pad(fraction[:, :-1], ((0,0),(1,0)))
    curve = (1-np.cos(np.arange(128)*math.pi/127))*.5
    envelope = prev[:,:,None] + (fraction-prev)[:,:,None]*curve
    correction = envelope.reshape(3,1,-1)*(x-b).numpy()
    t = np.arange(64);pole = math.exp(-2*math.pi*1500/44100)
    taps = (t+1)*(t+2)*pole**t/2
    taps /= taps.sum()
    expected = np.array([np.convolve(ch, taps)[:ch.size] for ch in correction.reshape(6,-1)]).reshape(3,2,-1)
    np.testing.assert_allclose(b.numpy()+expected, whole.numpy(), atol=1e-7, rtol=1e-6)
    np.testing.assert_allclose(filter_impulse().numpy(), taps, atol=1e-8)


@pytest.mark.parametrize("bass_waveform", [0, 16])
def test_filtered_combined_graph_and_bass_partition_carry_the_gain_and_fir_history(tmp_path, bass_waveform):
    ort = pytest.importorskip("onnxruntime")
    torch.set_num_threads(1)
    torch.manual_seed(166)
    dims = dict(band_width=16, global_width=16, layers=1, feature_n_fft=1024)
    raw = SpecialistSeparator(source="bass", waveform_basis=bass_waveform, **dims).eval()
    gate = BassAgreementGate([.16,.10,.10,0.,0.])
    bass = FilteredBassSeparator(raw, gate)
    model = IndependentStems(drums=SpecialistSeparator(source="drums", waveform_basis=16, **dims).eval(),
                             bass=bass, vocals=BandSeparator(sources=("vocals",), **dims).eval())
    assert bass.compute_budget()["persistent_state_bytes_fp32"] - raw.compute_budget()["persistent_state_bytes_fp32"] == 508
    path = tmp_path/"combined.onnx"
    report = export_fp32(model, path)
    assert report["state_count"] == 15 + bool(bass_waveform)
    assert report["architecture"]["models"]["bass"]["output_correction"] == bass.correction.specification()
    contract = report["interface"]
    group = contract["state_groups"]["bass"];start = group["offset"];stop = start+group["count"]
    assert contract["state_names"][stop-2:stop] == ["bass_readout_gain","bass_readout_fir_history"]
    assert contract["input_shapes"][stop-1:stop+1] == [[1,1], [1,2,63]]
    parts = partition_model(path, tmp_path/"parts")
    assert parts["branches"][1]["state_count"] == 6+bool(bass_waveform)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    combined = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    child = ort.InferenceSession(str(tmp_path/"parts/bass.onnx"), options, providers=["CPUExecutionProvider"])
    native_state = model.initial_state(1)
    state = [x.numpy() for stem_state in native_state for x in stem_state]
    previous = np.zeros((1,2,128), np.float32)
    for i in range(9):
        audio = (torch.randn(1,2,128)*.1 if i in range(1,7) else torch.zeros(1,2,128))
        with torch.inference_mode():
            y = model.render(audio, native_state)
        actual = combined.run(None,dict(zip(contract["input_names"],[audio.numpy(),*state],strict=True)))
        branch = child.run(None,dict(zip(parts["branches"][1]["input_names"],[audio.numpy(),*state[start:stop]],strict=True)))
        for got,want in zip(branch,[actual[0][:,1:2],*actual[1+start:1+stop]],strict=True):
            np.testing.assert_allclose(got,want,rtol=2e-5,atol=1e-5)
        np.testing.assert_allclose(actual[0],y.deployed.numpy(),rtol=2e-5,atol=1e-5)
        np.testing.assert_array_equal(actual[0][:,3],previous-((actual[0][:,0]+actual[0][:,1])+actual[0][:,2]))
        for got,want in zip(actual[1:],(t for s in y.state for t in s),strict=True):
            np.testing.assert_allclose(got,want.numpy(),rtol=2e-5,atol=5e-5)
        native_state=y.state;state=actual[1:];previous=audio.numpy()
    with pytest.raises(ValueError,match="inventory"):
        bass.render(audio,bass.initial_state(1)[:-1])
