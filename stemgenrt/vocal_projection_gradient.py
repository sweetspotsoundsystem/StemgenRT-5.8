"""Derivative of the per-hop nearest admissible waveform with fixed mixture and anchor."""
import torch

from . import bounded_residual_vocals as bounds, dual_bound_bass
from .hopwise_solo_bass import _hops


def inner(a, b):
    return (a*b).sum((1, 3), keepdim=True)


def divide(a, norm):
    return a / torch.where(norm > 0, norm, torch.ones_like(norm))


class NearestVocal(torch.autograd.Function):
    """Use the shipped float32 projection and differentiate its continuous geometry."""
    @staticmethod
    def forward(ctx, mix, anchor, proposed, refine_roundoff=False):
        if mix.requires_grad or anchor.requires_grad:
            raise ValueError("The mixture and established vocal waveform must be frozen")
        ctx.save_for_backward(mix, anchor, proposed)
        return dual_bound_bass.project(mix, anchor, proposed, bounds.BOUND_DB, refine_roundoff=refine_roundoff)

    @staticmethod
    def backward(ctx, output_grad):
        mix, anchor, proposed = ctx.saved_tensors
        m, v, y, g = (_hops(x).double() for x in (mix, anchor, proposed, output_grad))
        origin_limit = bounds.FACTOR * inner(v, v)
        mixture_limit = bounds.FACTOR * inner(v-m, v-m)
        displacement = y-m
        y2, offset2 = inner(y, y), inner(displacement, displacement)
        origin_point = y * divide(origin_limit, y2).clamp(0, 1).sqrt()
        mixture_point = m + displacement * divide(mixture_limit, offset2).clamp(0, 1).sqrt()

        def sphere_grad(vector, length2, limit):
            unit = divide(vector, length2.sqrt())
            scale = divide(limit.sqrt(), length2.sqrt())
            return scale * (g - unit*inner(unit, g))

        # Both active spheres meet in a sphere in a plane normal to the mixture.
        distance = inner(m, m).sqrt()
        axis = divide(m, distance)
        height = bounds.FACTOR*inner(v, axis) + (1-bounds.FACTOR)*distance*.5
        radius = origin_limit.sqrt()
        circle_radius = ((radius-height)*(radius+height)).clamp_min(0).sqrt()
        perpendicular = y-axis*inner(axis, y)
        length = inner(perpendicular, perpendicular).sqrt()
        unit = divide(perpendicular, length)
        tangent = g-axis*inner(axis, g)
        circle = divide(circle_radius, length) * (tangent-unit*inner(unit, tangent))
        result = torch.where(length > 0, circle, 0.)
        result = torch.where(inner(mixture_point, mixture_point) <= origin_limit,
                             sphere_grad(displacement, offset2, mixture_limit), result)
        origin_active = (distance == 0) | (inner(origin_point-m, origin_point-m) <= mixture_limit)
        result = torch.where(origin_active, sphere_grad(y, y2, origin_limit), result)
        result = torch.where((y2 <= origin_limit) & (offset2 <= mixture_limit), g, result)
        # When either ball is a singleton the physical output is independent of the proposal.
        result = torch.where((origin_limit > 0) & (mixture_limit > 0), result, 0.)
        proposal_grad = result.flatten(-2)[..., :proposed.shape[-1]].to(proposed.dtype)
        return (None, None, proposal_grad, None)[:len(ctx.needs_input_grad)]
