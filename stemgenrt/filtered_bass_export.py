"""One-hop export of the trained correction together with the Bass specialist that supplies it."""
import copy

from torch import nn

from . import specialist_export
from .filtered_bass import EXTRA_NAMES, EXTRA_SHAPES


def interface(child):
    base = specialist_export.interface(child.base)
    return {"state_names": [*base["state_names"], *EXTRA_NAMES],
            "input_names": [*base["input_names"], *EXTRA_NAMES],
            "output_names": [*base["output_names"], *("next_" + k for k in EXTRA_NAMES)],
            "input_shapes": [*base["input_shapes"], *(list(shape) for shape in EXTRA_SHAPES)],
            "output_shapes": [*base["output_shapes"], *(list(shape) for shape in EXTRA_SHAPES)]}


class FilteredBassStreamingWrapper(nn.Module):
    def __init__(self, child):
        super().__init__()
        self.specialist = specialist_export.make_export_copy(child.base)
        self.correction = copy.deepcopy(child.correction).cpu()

    @property
    def model(self):
        return self.specialist.model

    def initial_state(self):
        base = self.model.initial_state(1)
        return (*base, *self.correction.initial_state(1, base[0].device))

    def forward(self, audio, *states, carrier=None):
        base = self.specialist(audio, *states[:-2], carrier=carrier)
        physical = states[0][..., -128:]
        emitted, next_gain, next_history = self.correction(physical, base[0][:, 0], states[-2], states[-1])
        return emitted[:, None], *base[1:], next_gain, next_history


def make_export_copy(child):
    return FilteredBassStreamingWrapper(child).eval().requires_grad_(False)
