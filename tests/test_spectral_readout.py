import numpy as np
import onnxruntime as ort
import pytest
import torch

from stemgenrt import spectral_readout as method
from stemgenrt.bounded_readout_evaluation import excess
from stemgenrt.spectral_readout_training import sampled_hops, students


@torch.inference_mode()
def test_identity_and_complex_coefficients_against_numpy():
    torch.manual_seed(83)
    stems = torch.randn(4, 1, 2, 128)
    history = torch.randn(1, 4, 2, 896)
    joined = np.concatenate((history.numpy()[0], stems[:, 0].numpy()), axis=-1)
    window = np.r_[(1 - np.cos(np.pi * np.arange(1, 897) / 896)) / 2, np.ones(128)]
    spectrum = np.fft.rfft(joined * window)
    rise = (1 - np.cos(np.pi * np.arange(16) / 16)) / 2
    taper = np.r_[rise, np.ones(96), rise[::-1]]
    for arm in method.RECIPE.arms:
        head = method.SpectralReadout(arm).eval()
        bass, vocal, previous = head(*stems, history)
        assert torch.equal(bass, stems[2]) and torch.equal(vocal, stems[3])
        np.testing.assert_array_equal(previous[0], joined[..., -896:])
        head.decoder.bias[1] = .006
        bass, vocal, _ = head(*stems, history)
        assert torch.equal(vocal, stems[3])
        if arm == "gain":
            assert torch.equal(bass, stems[2])
        else:
            change = 1j * (.75 * np.tanh(.006)) * spectrum[1]
            change[:, [0, -1]] = change[:, [0, -1]].real
            delta = np.fft.irfft(change)[..., -128:] * taper
            original = joined[2, :, -128:]
            radius = min(np.expm1(.08 * np.log(10) / 20) * np.linalg.norm(stems[0, 0].numpy() - original),
                         np.expm1(.20 * np.log(10) / 20) * np.linalg.norm(original))
            expected = original + delta * min(1., radius / np.linalg.norm(delta))
            np.testing.assert_allclose(bass[0], expected, rtol=2e-6, atol=2e-7)
            assert np.max(abs(delta)) > .001


@torch.inference_mode()
def test_streaming_history_protection_and_stereo_symmetries():
    torch.manual_seed(184)
    stems = torch.randn(4, 1, 2, 9 * 128)
    past = torch.randn(1, 4, 2, 896)
    head = method.SpectralReadout("phase").eval()
    head.decoder.weight.normal_(std=.14)
    bass, vocals, last = head(*stems, past)
    assert excess(stems[0], tuple(stems[2:]), (bass, vocals)) < 2e-6
    swapped = head(*stems.flip((2,)), past.flip((2,)))
    negative = head(*(-stems), -past)
    for i, actual in enumerate((bass, vocals, last)):
        torch.testing.assert_close(swapped[i], actual.flip((-2,)))
        torch.testing.assert_close(negative[i], -actual)
    pieces = []
    for block in stems.split(128, dim=-1):
        b, v, past = head(*block, past)
        pieces.append(torch.stack((b, v)))
    torch.testing.assert_close(torch.cat(pieces, dim=-1), torch.stack((bass, vocals)), atol=1e-6, rtol=2e-5)
    assert torch.equal(past, last)


def test_deterministic_stratified_hops_and_cuda_only_fitting():
    address = {"id": "a1", "offset": 18944, "guard": "bass_absent", "donor": None}
    indices = sampled_hops(address, 1379, 83)
    edges = np.arange(33) * 1379 // 32
    assert all(lo <= k < hi for lo, k, hi in zip(edges[:-1], indices, edges[1:], strict=True))
    assert indices == sampled_hops(dict(reversed(list(address.items()))), 1379, 83)
    assert indices != sampled_hops(dict(address, donor={"id": "b2", "offset": 128}), 1379, 83)
    with pytest.raises(ValueError, match="CUDA"):
        students(torch.device("cpu"))


@torch.inference_mode()
def test_phase_onnx_carries_real_history_and_matches_native(tmp_path):
    class OneHop(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.readout = method.SpectralReadout("phase")

        def forward(self, mix, drum, bass, vocal, history):
            return self.readout.export_hop(mix, drum, bass, vocal, history)

    torch.manual_seed(427)
    module = OneHop().eval()
    module.readout.decoder.weight.normal_(std=.1)
    args = tuple(torch.randn(1, 2, 128) for _ in range(4))
    history = torch.randn(1, 4, 2, 896)
    names = ["mixture", "drums", "bass", "vocals", "history"]
    path = tmp_path / "readout.onnx"
    torch.onnx.export(module, (*args, history), str(path), input_names=names, opset_version=17, dynamo=False)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    state = history.numpy()
    for _ in range(5):
        args = tuple(torch.randn(1, 2, 128) for _ in range(4))
        expected = module.readout(*args, history)
        values = [x.numpy() for x in args] + [state]
        b, v, state = session.run(None, dict(zip(names, values, strict=True)))
        for actual, truth in zip((b, v), expected[:2], strict=True):
            np.testing.assert_allclose(actual, truth.numpy(), rtol=2e-5, atol=2e-6)
        history = expected[2]
        np.testing.assert_array_equal(state, history.numpy())
