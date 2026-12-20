from types import SimpleNamespace

import pytest
import torch

from stemgenrt.drum_conditioned_bass import HOP, stream
from stemgenrt.source_consistency import render_bass


class DelayedAccumulator(torch.nn.Module):
    """One-hop delayed stereo output with memory and a differentiable scalar."""

    def __init__(self):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.tensor(.375))
        self.sizes = []

    def render(self, wave, state=None):
        self.sizes.append(wave.shape[-1])
        if state is None:
            previous = torch.zeros_like(wave[..., :HOP])
            memory = torch.zeros_like(previous)
        else:
            previous, memory = state
        aligned, emitted = [], []
        for frame in wave.split(HOP, dim=-1):
            memory = .75 * memory + previous * self.gain
            aligned.append(previous)
            emitted.append(memory)
            previous = frame
        return SimpleNamespace(state=(previous, memory), delayed_mixture=torch.cat(aligned, -1),
                               deployed=torch.cat(emitted, -1)[:, None])


def test_bounded_training_carries_scored_state_and_gradient_across_blocks():
    model = DelayedAccumulator()
    data = torch.randn(2, 2, 13 * HOP, generator=torch.Generator().manual_seed(188))
    warm = 5 * HOP
    outputs, gradients = [], []
    for block in (None, 3 * HOP):
        model.sizes.clear()
        wave = data.clone().requires_grad_()
        result = render_bass(model, wave, warm, block=block)
        gradients.append(torch.autograd.grad(result[..., -HOP:].sum(), (model.gain, wave)))
        outputs.append(result.detach())
        if block:
            assert max(model.sizes) == block
    torch.testing.assert_close(outputs[0], outputs[1], atol=0, rtol=0)
    for full, split in zip(*gradients, strict=True):
        torch.testing.assert_close(full, split, atol=0, rtol=0)
    assert gradients[1][1][..., :warm].count_nonzero() == 0
    assert gradients[1][1][..., warm:warm+HOP].abs().min() > 0


def test_bounded_reference_preserves_partial_tail_and_only_calls_whole_hops():
    data = torch.linspace(-.75, .5, 2 * (9 * HOP + 7)).reshape(1, 2, -1)
    model = DelayedAccumulator()
    expected = stream(model, data, "cpu")
    model.sizes.clear()
    actual = stream(model, data, "cpu", block=3 * HOP)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert actual.shape == data.shape and max(model.sizes) == 3 * HOP
    assert all(length % HOP == 0 for length in model.sizes)
    with pytest.raises(ValueError, match="whole number of hops"):
        render_bass(model, data, 3 * HOP, block=HOP + 1)
