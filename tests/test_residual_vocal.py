from types import SimpleNamespace

import numpy as np
import pytest
import torch

from stemgenrt import residual_vocal as model
from stemgenrt.residual_vocal_training import fit_grid


def test_vocal_only_render_preserves_frozen_stems_and_uses_one_extra_voice_call(monkeypatch):
    wave = torch.linspace(-.3, .41, 890).reshape(1, 2, -1)
    calls = []
    def base(peers, x, device):
        return .2*x, .13*x, .09*x, {"second_pass": .08*x}
    def child(peer, x, device):
        calls.append(peer)
        return .35*x
    monkeypatch.setattr(model.cascade, "outputs", base)
    monkeypatch.setattr(model.cascade, "stream", child)
    for arm in (*model.ARMS, model.CONTROL):
        result = model.render({"vocals": "voice"}, wave, "cpu", .5, {arm: .25}, arm)
        drums, bass, vocals, other = result.unbind(1)
        assert torch.equal(drums, .13*wave)
        assert torch.equal(bass, .2*wave + .5*(.08*wave))
        assert torch.equal(other, wave - ((drums+bass)+vocals))
        if arm == "activity":
            assert torch.equal(vocals[..., :128], (.09*wave)[..., :128])
        else:
            torch.testing.assert_close(vocals, .09*wave + .25*(.35*(wave-((drums+bass)+.09*wave))))
    assert calls == ["voice"] * 3
    with pytest.raises(ValueError, match="CUDA"):
        fit_grid([], "constant", "cpu")


def test_vocal_partition_host_matches_offline_activity_with_tail_and_reset():
    shape = [1, 2, 128]
    common = dict(sample_rate=44100, hop_samples=128, child_weight_sha256={"vocals": "fixture"})
    first = common | dict(arm="second_pass", graph_alignment_samples=256, interface=dict(
        input_names=["wave", "n", "old", "new"], input_shapes=[shape, [1], shape, shape]))
    parent = common | dict(graph_alignment_samples=128, onnx_sha256="parent")
    partition = dict(source="vocals", parent_sha256="parent", state_count=1,
                     input_names=["wave", "prior"], output_names=["separated_chunk", "next"])
    class Base:
        def run(self, names, x):
            old = x["old"]
            d, b, v = .13*old, .24*old, .11*old
            return np.stack((d, b, v, old-((d+b)+v)), 1), x["new"], x["wave"]
    class Voice:
        def get_inputs(self):
            return [SimpleNamespace(name=k, shape=shape) for k in partition["input_names"]]
        def get_outputs(self):
            return [SimpleNamespace(name=k) for k in partition["output_names"]]
        def run(self, names, x):
            return (.35*x["prior"])[:, None], x["wave"]
    with pytest.raises(ValueError, match="partition"):
        model.ResidualVocalSession(Base(), first, Voice(), partition | {"source": "bass"}, parent, "constant", .25)
    n = 128*23+37
    rng = np.random.default_rng(555)
    wave = rng.standard_normal((1, 2, n), dtype=np.float32)*.045
    wave[..., :128*5] *= .003
    wave[..., 128*10:128*15] = 0
    d, b, v = .13*wave, .24*wave, .11*wave
    extra = .35*(wave-((d+b)+v))
    gate = model.cascade.activity(torch.from_numpy(wave), torch.from_numpy(v), "cpu").numpy()[:, None]
    for arm in model.ARMS:
        engine = model.ResidualVocalSession(Base(), first, Voice(), partition, parent, arm, .25)
        def run():
            blocks = []
            for start in range(0, n, 128):
                part = wave[..., start:start+128]
                blocks.append(engine.step(np.pad(part, ((0,0),(0,0),(0,128-part.shape[-1]))), part.shape[-1]))
            blocks.extend(engine.step(np.zeros(shape, np.float32), 0) for _ in range(3))
            assert not np.any(blocks[:3])
            assert not np.any(blocks[-1][..., 37:])
            return np.concatenate(blocks[3:], -1)[..., :n]
        full = run()
        engine.reset()
        np.testing.assert_array_equal(run(), full)
        np.testing.assert_array_equal(full[:, 0], d)
        np.testing.assert_array_equal(full[:, 1], b)
        np.testing.assert_allclose(full[:, 2], v+.25*(extra if arm == "constant" else gate*extra), atol=3e-8)
        np.testing.assert_array_equal(full[:, 3], wave-((d+b)+full[:, 2]))
