"""Reference-conditioned supervision for a causal rhythm guide.

Only the target generator sees the references. No fitted scale or fourth
network is required at playback. All target fitting is restricted to CUDA.
"""
import torch

from . import feasible_rhythm as guide, feasible_rhythm_data as data, smooth_rhythm

SCHEMA = "reference-weighted-rhythm-v1"
ARMS = ("joint", "twice", "shared", "split")
PRIMARY = "split"
BLOCK = 2048
FLOOR = .001
LIMIT = 2.


def finish_hop(dry, stems, changes, samples=guide.HOP):
    """Perform the mandatory smooth protection on just the valid returned samples."""
    return guide.finish_hop(dry, stems, changes, samples, protect=smooth_rhythm.protect)


def _require_cuda(*values):
    if not all(v.device == torch.device("cuda:0") for v in values) or not torch.cuda.is_available():
        raise RuntimeError("Reference target fitting requires CUDA")


def _ratio(x, y):
    return torch.where(y > 0, x / torch.where(y > 0, y, 1.), 0.)


@torch.no_grad()
def box(a, b, c, u, v):
    """Minimize a*x² + b*y² + 2*c*x*y - 2*(u*x+v*y) over [0,2]².

    a and b are the diagonal of the positive semidefinite Gram matrix.
    A constrained minimum lies inside the box or on one of its four edges.
    When the matrix is singular some minimum lies on an edge.
    """
    _require_cuda(a, b, c, u, v)
    if any(t.shape != a.shape or t.dtype != torch.float64 for t in (a, b, c, u, v)):
        raise ValueError("Expected aligned double precision coefficients")
    if not torch.isfinite(torch.stack((a, b, c, u, v))).all() or (a < 0).any() or (b < 0).any():
        raise ValueError("Invalid Gram coefficients")
    det = a*b - c.square()
    if (det < -1.e-13*(a*b)).any():
        raise ValueError("Indefinite Gram matrix")
    shared = _ratio(u+v, a+b+2*c).clamp(0., LIMIT)
    zero, one = torch.zeros_like(a), torch.ones_like(a)
    candidates = [(zero, zero), (one, one), (shared, shared),
                  (_ratio(b*u-c*v, det), _ratio(a*v-c*u, det))]
    for t in (zero, LIMIT*one):
        candidates.extend(((t, _ratio(v-c*t, b)), (_ratio(u-c*t, a), t)))
    x, y = (torch.stack(values).clamp(0., LIMIT) for values in zip(*candidates, strict=True))
    cost = x*(a*x-2*u) + y*(b*y-2*v) + 2*c*x*y
    i = cost.argmin(0, keepdim=True)
    dx, dy = (t.gather(0, i).squeeze(0) for t in (x, y))
    # Check the first-order conditions independently of candidate selection.
    scale = (a + b + c.abs() + u.abs() + v.abs()).clamp_min(1.e-22)
    for pos, derivative in ((dx, a*dx+c*dy-u), (dy, c*dx+b*dy-v),
                            (shared, (a+b+2*c)*shared-(u+v))):
        slack = 2.e-8*scale
        if (((pos > 0) & (derivative > slack)) | ((pos < LIMIT) & (derivative < -slack))).any():
            raise ArithmeticError("Invalid optimum on a training block")
    if not torch.isfinite(torch.stack((dx,dy,shared))).all():
        raise ArithmeticError("Invalid target scales")
    return shared, dx, dy


def _blocks(x):
    return x.double().unflatten(-1, (-1, BLOCK)).transpose(-3, -2).flatten(-2)


@torch.no_grad()
def select(dry, base, truth, change):
    """Fit the common and separate reliability scales on stereo training blocks."""
    _require_cuda(dry, base, truth, change)
    if (dry.ndim != 3 or dry.size(1) != 2 or dry.size(-1) == 0 or dry.size(-1) % BLOCK
            or base.shape != truth.shape or base.shape != (len(dry), 4, *dry.shape[1:])
            or change.shape != base[:, :2].shape
            or not all(t.dtype == torch.float32 for t in (dry, base, truth, change))):
        raise ValueError("Require complete stereo blocks with four source references")
    d, b = _blocks(change).unbind(1)
    rd, rb, _, ro = (_blocks(truth)-_blocks(base)).unbind(1)
    def dot(x, y):
        return (x*y).sum(-1)
    floor = (FLOOR * _blocks(dry).square().sum(-1)).clamp_min(1.e-12)
    wd, wb, wo = (torch.maximum(dot(r,r), floor).reciprocal() for r in (rd, rb, ro))
    a, t, c = (wd+wo)*dot(d,d), (wb+wo)*dot(b,b), wo*dot(d,b)
    u = wd*dot(d,rd) - wo*dot(d,ro)
    v = wb*dot(b,rb) - wo*dot(b,ro)
    common, alpha, beta = box(a, t, c, u, v)
    def error(x, y):
        drum, bass = x[..., None]*d, y[..., None]*b
        return sum(w*r.square().sum(-1) for w,r in (
            (wd,rd-drum), (wb,rb-bass), (wo,ro+drum+bass)))
    before = error(torch.zeros_like(alpha), torch.zeros_like(beta))
    joint = error(torch.ones_like(alpha), torch.ones_like(beta))
    shared, split = error(common,common), error(alpha,beta)
    values = torch.stack((before,joint,shared,split))
    if (not torch.isfinite(values).all() or (shared > torch.minimum(before,joint)+1.e-9).any()
            or (split > shared+1.e-9).any()):
        raise ArithmeticError("Target fit increased the weighted training error")
    return common, alpha, beta, values


@torch.no_grad()
def labels(mix, base, reference, joint, *, audit):
    """Use the same pre-roll and frozen teacher as the fixed-magnitude control."""
    _require_cuda(mix,base,reference,joint)
    if mix.size(-1) != data.LENGTH or data.WARM % BLOCK:
        raise ValueError("Unexpected context or partial fit block")
    delta = data.teacher_change(mix,base,joint)[:, :2]-base[:, :2]
    shared, a, b, err = select(*(t[..., data.WARM:] for t in (mix,base,reference,delta)))
    scales = torch.stack((shared,a,b))
    audit.append(dict(blocks=a.numel(), sums=scales.sum((1,2)).tolist(),
                      off=(scales==0).sum((1,2)).tolist(), full=(scales==LIMIT).sum((1,2)).tolist(),
                      cost=err.sum((1,2)).tolist()))
    def scale(x, y):
        factors = torch.stack((x,y), dim=1).float()[:, :, None, :, None]
        post = delta[..., data.WARM:].unflatten(-1, (-1, BLOCK))
        return torch.cat((delta[..., :data.WARM], (post*factors).flatten(-2)), dim=-1)
    return dict(joint=delta, twice=2.*delta, shared=scale(shared,shared), split=scale(a,b))
