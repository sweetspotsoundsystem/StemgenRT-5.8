import pytest
import torch

from stemgenrt import task_trained_drums as model


def test_four_conditioning_interventions_preserve_physical_source_labels():
    media = {k: torch.full((2, 512), gain) for k, gain in zip(("drums", "bass", "vocals", "other"), (.125, .25, .0625, .03125))}
    media["mixture"] = sum(media.values())
    addresses = model.schedule([{"offset": i} for i in range(8)])
    assert [r["guard"] for r in addresses] == list(model.GUARDS) * 2
    for guard in model.GUARDS:
        stem = "bass" if guard.startswith("bass") else "drums"
        solo = guard.endswith("solo")
        waves, refs = model.views(media, guard, 128, 256)
        assert torch.equal(waves[0], media["mixture"][..., :384])
        expected = media[stem] if solo else media["mixture"] - media[stem]
        assert torch.equal(waves[1], expected[..., :384])
        for key in refs:
            assert torch.equal(refs[key][0], media[key][..., 128:384])
            assert torch.equal(refs[key][1], refs[key][0] * ((key == stem) == solo))


def test_matched_losses_normalize_each_stem_and_weight_both_views():
    mix = torch.ones(2, 2, 256)
    old = {k: torch.full_like(mix, .5) for k in ("drums", "bass", "other")}
    truth = {k: torch.zeros_like(mix) for k in old}
    assert tuple(model.loss_terms(old, old, truth, mix)) == (1., 1., 1., 0.)
    pred = {**old, "bass": old["bass"].clone()}
    pred["bass"][0].zero_()
    direct, bass, other, drift = model.loss_terms(pred, old, truth, mix)
    assert direct == other == 1. and bass.item() == pytest.approx(.2) and drift == 0.


def test_frozen_recurrent_backward_mode_preserves_parent_state_on_exit():
    peer = torch.nn.Sequential(torch.nn.GRU(2, 3, batch_first=True), torch.nn.Dropout(.8)).eval().requires_grad_(False)
    with model.input_gradient(peer):
        assert peer[0].training and not peer[1].training and not peer.training
        assert all(not w.requires_grad for w in peer.parameters())
    assert not peer[0].training
    with pytest.raises(ValueError, match="dropout-free"):
        with model.input_gradient(torch.nn.GRU(2, 3, num_layers=2, dropout=.2)):
            pass


def test_native_drum_training_requires_cuda():
    with pytest.raises(RuntimeError, match="GPU"):
        model.step({"fit_device": "cuda", "stop_files": []}, {}, torch.nn.Linear(1, 1), {}, {}, {}, set())


def test_conditioning_preserves_the_last_warmup_hop_and_flushes_the_tail():
    from types import SimpleNamespace
    class DelayedDouble:
        def render(self, wave, state=None):
            prev = torch.zeros_like(wave[..., :128]) if state is None else state
            physical = torch.cat((prev, wave), -1)[..., :wave.shape[-1]]
            return SimpleNamespace(state=wave[..., -128:], delayed_mixture=physical, deployed=2 * physical[:, None])
    wave = torch.arange(2 * 768, dtype=torch.float32).reshape(1, 2, 768)
    child = DelayedDouble()
    donor = model.aligned_output(child, wave, 384)
    assert torch.equal(donor, 2 * wave)
    base = torch.zeros_like(wave[..., 384:])
    result = model.scored_outputs(donor, wave, base, base, torch.ones_like(base), child, .5, 384)
    assert torch.equal(result["bass"], -wave[..., 384:])
    assert torch.equal(result["other"], base)
