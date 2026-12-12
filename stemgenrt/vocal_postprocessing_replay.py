"""Replay the fixed Vocal correction and its certificates in a CUDA graph.

Use the same projection, float32 repairs, history update and knot arithmetic as
the frozen implementation. Evaluate the 18 fallback steps on every block and
mask their result using the original three feasibility tests. Retain independent
hop certificates and check the first two outputs against the original calls.
"""
import torch

from . import bounded_residual_vocals as bounds
from . import concurrent_origins as original
from . import cuda_block_replay as graphs
from . import vocal_correction_shrinkage as shrink


def nearest(mix, parent, proposal):
    """Tensor form of the dual-bound projection with roundoff refinement enabled."""
    m,b,y = (bounds.hopwise_solo_bass._hops(x).double() for x in (mix,parent,proposal))
    def inner(v,w):
        return (v*w).sum((1,3),keepdim=True)
    def divide(a,b):
        return a/torch.where(b>0,b,torch.ones_like(b))
    factor = bounds.FACTOR
    zero_limit = factor*inner(b,b)
    mix_limit = factor*inner(b-m,b-m)
    def feasible(v):
        return (inner(v,v)<=zero_limit)&(inner(v-m,v-m)<=mix_limit)

    # Test each one-ball projection. If neither is feasible, both surfaces are active.
    origin_projection = y*divide(zero_limit,inner(y,y)).clamp(0,1).sqrt()
    offset = y-m
    mix_projection = m+offset*divide(mix_limit,inner(offset,offset)).clamp(0,1).sqrt()
    distance = inner(m,m).sqrt()
    axis = divide(m,distance)
    height = factor*inner(b,axis)+(1-factor)*distance*.5
    radius = zero_limit.sqrt()
    radial = ((radius-height)*(radius+height)).clamp_min(0).sqrt()
    perpendicular = y-inner(y,axis)*axis
    alternative = b-inner(b,axis)*axis
    length = inner(perpendicular,perpendicular).sqrt()
    direction = torch.where(length>0,divide(perpendicular,length),
                            divide(alternative,inner(alternative,alternative).sqrt()))
    intersection = height*axis+radial*direction
    nearest = torch.where(inner(mix_projection,mix_projection)<=zero_limit,mix_projection,intersection)
    nearest = torch.where(inner(origin_projection-m,origin_projection-m)<=mix_limit,origin_projection,nearest)
    nearest = torch.where(distance==0,origin_projection,nearest)
    nearest = torch.where(feasible(y),y,nearest)

    # A point on the line of centres with equal relative margin in the two balls.
    center = m*divide(radius,radius+mix_limit.sqrt())
    rounded = nearest.float()
    one_step = torch.nextafter(rounded,center.float())
    interior = (nearest+(center-nearest)*(2.**-18)).float()
    rounded_ok = feasible(rounded.double())
    step_ok = feasible(one_step.double())
    interior_ok = feasible(interior.double())
    fallback = b.float()
    # The anchor is representable and meets both bounds. Keep the last admissible
    # FP32 point as we approach the continuous projection along that segment.
    low, high = torch.zeros_like(zero_limit), torch.ones_like(zero_limit)
    change = nearest-b
    for _ in range(18):
        mid = (low+high)*.5
        candidate = (b + mid*change).float()
        accept = feasible(candidate.double())
        fallback = torch.where(accept, candidate, fallback)
        low = torch.where(accept, mid, low)
        high = torch.where(accept, high, mid)
    fixed = torch.where(interior_ok, interior, fallback)
    fixed = torch.where(step_ok, one_step, fixed)
    out = torch.where(rounded_ok, rounded, fixed)
    return out.flatten(-2)[...,:mix.shape[-1]]


def interpolate(mix, voice, full, fraction, values):
    """Evaluate the previously validated knots and return the float32 feasibility flag."""
    low=(1.-2*fraction).clamp_min(0.);high=(2*fraction-1.).clamp_min(0.)
    alpha=(values[:,0,None,None]*low + values[:,1,None,None]*(1-low-high) + values[:,2,None,None]*high)[:,:,None,:,None]
    m,v,y=(shrink._hops(t).double()[None] for t in (mix,voice,full))
    zero=v.square().sum((2,4),keepdim=True)*bounds.FACTOR
    solo=(v-m).square().sum((2,4),keepdim=True)*bounds.FACTOR
    def feasible(x):
        x=x.double()
        return (x.square().sum((2,4),keepdim=True)<=zero)&((x-m).square().sum((2,4),keepdim=True)<=solo)
    change=y-v
    out=torch.where(alpha==1,y,torch.where(alpha==0,v,v+alpha*change)).float()
    # Both endpoints are feasible. Pull rounding failures toward the established endpoint.
    inward=(v+(alpha*(1.-2.**-18))*change).float()
    out=torch.where(feasible(out),out,torch.where(feasible(inward),inward,v.float()))
    return out.flatten(-2)[...,:mix.shape[-1]], torch.all(feasible(out))


def bound_check(mix, parent, result):
    m, v, y = (bounds.hopwise_solo_bass._hops(t).double() for t in (mix, parent, result))
    def energy(x):
        return x.square().sum((1, 3))
    before = torch.stack((energy(v), energy(v - m)), 1)
    after = torch.stack((energy(y), energy(y - m)), 1)
    return (after <= bounds.FACTOR * before).all()


def corrected(mix, voice, extra, history, drums, bass, knots):
    fraction, history = shrink.activity(mix, voice, history)
    projected = nearest(mix, voice, voice + .7 * extra)
    output, okay = interpolate(mix, voice, projected, fraction, knots[None])
    value = output[0]
    checks = (okay, bound_check(mix, drums, drums), bound_check(mix, bass, bass),
              bound_check(mix, voice, value), torch.isfinite(value).all())
    return value, history, torch.stack(checks)


def eager(mix, voice, extra, history, drums, bass, knots):
    fraction, history = shrink.activity(mix, voice, history)
    y = original.native.correction(mix, voice, extra, fraction, knots, refine_roundoff=True)
    for stem in (drums, bass):
        bounds.bound_ratios(mix, stem, stem)
    bounds.bound_ratios(mix, voice, y)
    return y, history


class Replay:
    """One fixed set of graph inputs on the caller's stream. Consume its outputs before reuse."""

    def __init__(self, function):
        self.function = function
        self.graph = None
        self.calls = self.checked = 0

    def capture(self, args):
        self.owner = torch.cuda.current_stream()
        self.inputs = [t.contiguous().clone() for t in args]
        self.side = torch.cuda.Stream()
        self.side.wait_stream(self.owner)
        with torch.cuda.stream(self.side):
            for _ in range(3):
                self.function(*self.inputs)
        self.owner.wait_stream(self.side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.side):
            self.outputs = self.function(*self.inputs)
        self.owner.wait_stream(self.side)

    def __call__(self, *args):
        if (not torch.is_inference_mode_enabled()
                or any(t.device != torch.device("cuda:0") or t.requires_grad for t in args)):
            raise ValueError("Expected CUDA inference tensors")
        if self.graph is None:
            self.capture(args)
        if torch.cuda.current_stream() != self.owner:
            raise ValueError("Incorrect graph stream")
        for dest, value in zip(self.inputs, args, strict=True):
            if dest.shape != value.shape or dest.dtype != value.dtype:
                raise ValueError("Incorrect graph input")
            dest.copy_(value)
        self.graph.replay()
        self.calls += 1
        return self.outputs


class Origins(original.Concurrent):
    """Only replay the fixed-size postprocessing blocks of a complete orientation."""

    def __init__(self, source):
        super().__init__(source, lanes=4)
        self.voice = Replay(corrected)
        self.enabled = False
        self.partial_voice = 0
        if (source.knots.shape != (3,) or source.knots.device != torch.device("cuda:0")
                or not torch.all((source.knots >= 0) & (source.knots <= 1))):
            raise ValueError("Invalid frozen Vocal calibration")

    def finish(self, dry, drums, voice, first, second, extra):
        if not self.enabled:
            return super().finish(dry, drums, voice, first, second, extra)
        src = self.source
        activity = original.cascade.activity(dry, first, "cuda")[:, None]
        bass = first + src.plan["teacher_gain"] * (activity * (second - first))
        history = torch.zeros((len(dry), 2, shrink.WINDOW - 1), device="cuda", dtype=torch.float64)
        adjusted = torch.empty_like(voice)
        block = original.cascade.BLOCK
        for left in range(0, dry.size(-1), block):
            if left % (16 * block) == 0:
                original.full.allowed(src.plan)
            sl = slice(left, left + block)
            m, v, x, d, b = (a[..., sl].cuda() for a in (dry, voice, extra, drums, bass))
            args = (m, v, x, history, d, b, src.knots)
            if m.size(-1) == block:
                y, state, flags = self.voice(*args)
                if not flags.all():
                    raise ArithmeticError("Postprocessing violated a physical hop bound")
                if self.voice.calls <= 2:
                    reference = eager(*args)
                    if not all(graphs.identical(a, z) for a, z in zip((y, state), reference, strict=True)):
                        raise ArithmeticError("Incorrect Vocal waveform or activity state")
                    self.voice.checked += 1
                # Own the history before the next replay can overwrite the result.
                history = state.clone()
            else:
                y, history = eager(*args)
                self.partial_voice += 1
            adjusted[..., sl] = y.cpu()
        return torch.stack((drums, bass, adjusted, dry - ((drums + bass) + adjusted)), 1)[0].numpy()
