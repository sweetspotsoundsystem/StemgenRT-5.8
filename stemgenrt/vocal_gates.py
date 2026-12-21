"""Low-rank changes to the update gates of the band-local Vocal GRUs."""
import copy

import torch
from torch import nn

from .banded import BandSeparator

ARMS = ("ordinary", "paired")
RANK = 8


class UpdateGate(nn.Module):
    """One low-rank change shared between the input and recurrent update-gate matrices."""

    def __init__(self, width, device):
        super().__init__()
        self.width = width
        self.right = nn.Parameter(torch.empty(RANK, 2*width, device=device))
        self.left = nn.Parameter(torch.zeros(width, RANK, device=device))
        self.shift = nn.Parameter(torch.zeros(width, device=device))
        nn.init.orthogonal_(self.right)

    def changes(self, layer):
        # The middle third of an nn.GRU stores z. A large z retains the old hidden state.
        dx, dh = (self.left @ self.right).chunk(2, 1)
        values = {}
        for name, delta in (("weight_ih_l0", dx), ("weight_hh_l0", dh), ("bias_ih_l0", self.shift)):
            original = getattr(layer, name)
            reset, update, new = original.chunk(3, 0)
            if update.shape != delta.shape:
                raise ValueError("Mismatched update gate")
            values[name] = torch.cat((reset, update+delta, new), 0)
        return values


def check(parent):
    if (not isinstance(parent, BandSeparator) or tuple(parent.sources) != ("vocals",)
            or len(parent.backbone.local) != parent.layers or parent.layers != 2
            or any(p.requires_grad or p.dtype != torch.float32 for p in parent.parameters())
            or any(r.num_layers != 1 or r.dropout != 0. or r.bidirectional for r in parent.modules()
                   if isinstance(r, nn.GRU))):
        raise ValueError("Expected a frozen single-source two-layer band Vocal model")


class LocalUpdate(nn.Module):
    """Start at exact identity. Do not change any candidate, reset, global or mask weight."""

    def __init__(self, parent):
        super().__init__()
        check(parent)
        device = parent.analysis_window.device
        self.layers = nn.ModuleList(UpdateGate(parent.band_width, device) for _ in range(parent.layers))

    def specification(self):
        return dict(rank=RANK, layers=len(self.layers), tensors=sum(1 for _ in self.parameters()),
                    coefficients=sum(x.numel() for x in self.parameters()), role="local_update_gate")

    def weights(self, parent):
        return {f"backbone.local.{i}."+k:value for i, (gate, gru) in enumerate(
                zip(self.layers, parent.backbone.local, strict=True)) for k, value in gate.changes(gru).items()}

    def forward(self, parent, audio, state=None):
        return torch.func.functional_call(parent, self.weights(parent), (audio, state), strict=False)

    @torch.no_grad()
    def fold(self, parent):
        check(parent)
        result = copy.deepcopy(parent).eval()
        native = dict(result.named_parameters())
        for key, value in self.weights(parent).items():
            if not torch.isfinite(value).all():
                raise ValueError("Non-finite gate value")
            native[key].copy_(value)
        for gru in result.modules():
            if isinstance(gru, nn.GRU):
                gru.flatten_parameters()
        return result


def matched(parent):
    first = LocalUpdate(parent)
    return nn.ModuleDict({ARMS[0]: first, ARMS[1]: copy.deepcopy(first)})
