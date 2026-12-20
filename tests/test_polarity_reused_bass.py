import pytest
import torch

from stemgenrt import polarity_reused_bass as model


def test_input_and_output_gates_have_different_physical_roles():
    mix = torch.tensor([[[.4, -.2, .1], [.5, .3, -.4]]])
    drum, first = mix * .3, mix * .4
    gate = torch.tensor([[[0., .5, 1.]]])
    def bass(x):
        return x * .6 + .3 * x.square()
    for arm in model.ARMS:
        reduced = model.conditioned_input(mix, drum, gate, arm)
        derived = model.difference(bass(reduced), first, gate, arm)
        if arm in model.ROUTED:
            sign = -1 if arm == "flipped_reuse" else 1
            expected = sign * bass(sign * (mix-gate*drum)) - first
            assert torch.equal(derived[..., 0], (sign * bass(sign*mix) - first)[..., 0])
        else:
            sign = -1 if arm == "flipped_donor" else 1
            expected = gate * (sign * bass(sign*(mix-drum)) - first)
            assert torch.count_nonzero(derived[..., 0]) == 0
        torch.testing.assert_close(derived, expected)
    with pytest.raises(ValueError, match="conditioning"):
        model.conditioned_input(mix, drum, gate, "unknown")


def test_each_deployable_arm_invokes_two_bass_streams_and_one_of_each_peer(monkeypatch):
    from collections import Counter
    counts = Counter()
    def stream(child, waves, device):
        counts[child] += 1
        return (waves.square() + .25 * waves) if child == "bass" else .125 * waves
    monkeypatch.setattr(model.cascade, "stream", stream)
    peers = {role: role for role in ("drums", "bass", "vocals")}
    wave = torch.linspace(-.4,.5,1010).reshape(1,2,-1)
    for arm in model.ARMS:
        counts.clear()
        out = model.render(peers, wave, "cpu", .53, arm)
        assert counts == {"bass":2, "drums":1, "vocals":1}
        assert torch.equal(out[:,3],wave-((out[:,0]+out[:,1])+out[:,2]))
