"""Certify the frozen backward separator with a small inward margin before float32 rounding."""
import numpy as np
import torch

from . import reverse_context_fusion as fusion
from . import solo_mute_protection as bounds


MAX_RETREAT = 2.0 ** -12
MULTIPLIERS = (1, 2, 4, 8, 16)


def _project(dry, released, candidate):
    baseline, offsets, radii, delta, gain = bounds._direction_and_limit(dry, released, candidate)
    mixture = dry[:, None].double()
    mix_energy = bounds._energy(mixture)
    coefficient = (baseline * mixture).sum((-1, -2), keepdim=True) / mix_energy.clamp_min(1e-300)
    # Orthogonal projection leaves only the component along the dry waveform.
    # Dropping its perpendicular component lowers both silence error and solo error.
    anchor = coefficient * mixture
    step = gain * delta
    reference_energy = mix_energy + bounds._energy(baseline).sum(1, keepdim=True)
    relative_size = (bounds._energy(step).sum(1, keepdim=True) / reference_energy.clamp_min(1e-300)).sqrt()
    retreat = relative_size.clamp(max=MAX_RETREAT)
    output = released.clone()
    done = torch.zeros_like(retreat, dtype=torch.bool)
    for multiplier in MULTIPLIERS:
        weight = multiplier * retreat
        correction = (1.0 - weight) * step + weight * (anchor - baseline)
        proposal = bounds._restore(dry, baseline, correction, 1.0)
        within = bounds._certified(proposal, baseline, offsets, radii)
        output = torch.where(within & ~done, proposal, output)
        done = done | within
        if done.all():
            break
    if not bounds._certified(output, baseline, offsets, radii).all():
        raise ArithmeticError("Returned source exceeded its registered energy bound")
    return output, (output != released).flatten(1).any(1)


def protect(dry, released, candidate):
    return bounds._apply_blocks(dry, released, candidate, bounds.BLOCK, _project)


def render_fitted(wave, separator, weights):
    released, extra = fusion.passes(wave, separator, ("reverse",))
    raw = fusion.blend(wave, released, extra["reverse"], weights)
    result, _ = protect(torch.from_numpy(np.asarray(wave)), torch.from_numpy(released), torch.from_numpy(raw))
    return result.numpy()
