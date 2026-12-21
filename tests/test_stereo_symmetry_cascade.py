import numpy as np
import pytest
import torch

from stemgenrt import stereo_symmetry_cascade as model


def test_inverse_stereo_views_and_four_member_average_are_equivariant():
    wave = torch.arange(34, dtype=torch.float32).reshape(1, 2, 17) / 31 - .4
    def separate(x):
        y = x.clone()
        y[:, 0] += .1 * x[:, 1].square()
        y[:, 1] *= .6
        return y
    def average(x):
        members = {op: model.transform(separate(model.transform(x, op)), op) for op in model.GROUPS["group"]}
        return members["identity"] + model.direction(members, "group")
    reference = average(wave)
    for op in model.GROUPS["group"]:
        assert torch.equal(model.transform(model.transform(wave, op), op), wave)
        torch.testing.assert_close(model.transform(average(model.transform(wave, op)), op), reference, rtol=0, atol=2e-16)


def test_shared_graph_carries_separate_states_and_preserves_physical_tail():
    class DelayedGraph:
        def run(self, names, feeds):
            previous = feeds["older"]
            drums = .25 * previous
            bass = np.stack((previous[:, 0] ** 2, .3 * previous[:, 0]), axis=1)
            vocals = -.1 * previous
            stems = np.stack((drums, bass, vocals, previous - ((drums + bass) + vocals)), axis=1)
            return stems, feeds["newer"], feeds["hop"].copy()
    shape = (1, 2, 128)
    info = dict(arm="second_pass", graph_alignment_samples=256, sample_rate=44100, hop_samples=128,
                interface=dict(input_shapes=[shape, (1,), shape, shape], input_names=["hop", "valid", "older", "newer"]))
    host = model.StereoSymmetrySession(DelayedGraph(), info, "group", 1.)
    original = np.linspace(-.5, .6, 256, dtype=np.float32).reshape(shape)
    tail = original.copy()
    tail[..., 17:] = 0
    zero = np.zeros(shape, np.float32)
    def run():
        return [host.step(x, valid) for x, valid in ((original, 128), (original, 17), (zero, 0), (zero, 0))]
    outputs = run()
    host.reset()
    assert all(np.array_equal(x, y) for x, y in zip(run(), outputs))
    assert not np.any(outputs[:2])
    for x, pred in zip((original, tail), outputs[2:], strict=True):
        expected_bass = .15 * x[:, ::-1]
        np.testing.assert_allclose(pred[:, 1], expected_bass, atol=3e-8)
        np.testing.assert_array_equal(pred[:, 3], x - ((pred[:, 0] + pred[:, 1]) + pred[:, 2]))


def test_stereo_symmetry_fit_requires_cuda():
    with pytest.raises(ValueError, match="CUDA"):
        model.fit_strength(torch.ones(2, dtype=torch.float64))
