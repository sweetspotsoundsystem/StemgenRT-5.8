"""Training only. Penalize the largest extra error a DJ can reveal by moving faders.

Each group uses its own four gains in [0, 1]. Normalize by the dry energy
of the entire clip so that a pause in one group has no special weight.
The static comparison shares one setting across all groups. The original
training loss is retained for every arm, including its physical examples.
"""
from itertools import combinations

import torch

from . import specialist_exchange_objective as loss
from . import window_remix_training as base

ARMS = ("local","joint","static")
GROUPS = 8
SCALE = .01
WEIGHT = .06
MIN_POWER = 1.e-12


def square_bases(like):
    """Six maps from [1,x,y] to foreground gains relative to Other.

    A positive maximum uses the full gain range by homogeneity. Equal
    shifts cancel because Other is a residual. Complementing all gains
    negates the error, so six high/low pairs cover the twelve faces.
    """
    axes = torch.eye(3,dtype=torch.float64,device=like.device)
    basis = torch.cat((axes,-torch.ones_like(axes[:1])))
    rows = []
    for i,j in combinations(range(4),2):
        k,l = sorted({0,1,2,3}-{i,j})
        rows.append(torch.stack((basis[i],basis[k],basis[l])))
    return torch.stack(rows)


@torch.no_grad()
def maximizing_direction(matrix,bases):
    """Solve a batch of six square problems. Prefer zero in a tie with neutral."""
    if (matrix.ndim!=3 or matrix.size(0)<1 or matrix.shape[1:]!=(3,3)
            or bases.shape!=(6,3,3) or bases.device!=matrix.device or bases.requires_grad
            or matrix.dtype!=torch.float64 or bases.dtype!=torch.float64):
        raise ValueError("Expected double precision stereo moments and fader bases")
    q = bases@matrix[:,None]@bases.transpose(-1,-2)
    q = .5*(q+q.transpose(-1,-2))
    a,b,c = q[:,:,1,1],q[:,:,1,2],q[:,:,2,2]
    d,e = q[:,:,0,1],q[:,:,0,2]
    zero,one = torch.zeros_like(a),torch.ones_like(a)
    # Four corners and the stationary points of four concave edges.
    da,dc = torch.where(a<0.,a,one),torch.where(c<0.,c,one)
    x0 = torch.where(a<0.,-d/da,zero).clamp(0.,1.)
    x1 = torch.where(a<0.,-(d+b)/da,zero).clamp(0.,1.)
    y0 = torch.where(c<0.,-e/dc,zero).clamp(0.,1.)
    y1 = torch.where(c<0.,-(e+b)/dc,zero).clamp(0.,1.)
    # An interior maximum along a flat direction also reaches an edge.
    det = a*c-b*b
    unique = (a<0.)&(c<0.)&(det>0.)
    denominator = torch.where(unique,det,one)
    x = (b*e-c*d)/denominator
    y = (b*d-a*e)/denominator
    valid = unique&(x>=0.)&(x<=1.)&(y>=0.)&(y<=1.)
    xs = torch.stack((zero,zero,one,one,x0,x1,zero,one,torch.where(valid,x,zero)),-1)
    ys = torch.stack((zero,one,zero,one,zero,one,y0,y1,torch.where(valid,y,zero)),-1)
    candidates = torch.stack((torch.ones_like(xs),xs,ys),-1)
    moves = (candidates@bases).flatten(1,2)
    values = ((moves@matrix)*moves).sum(-1)
    best,index = values.max(-1)
    selected = moves.gather(1,index[:,None,None].expand(-1,1,3)).squeeze(1)
    return torch.where((best>0.)[:,None],selected,torch.zeros_like(selected))


def worst_extra(matrix,bases):
    """Differentiate the chosen direction only, a subgradient at tied optima."""
    move = maximizing_direction(matrix,bases)
    return ((matrix*move[:,None,:])*move[:,:,None]).sum((1,2)).clamp_min(0.)


def moments(error,energy):
    """Stereo error energy per time group relative to the full dry passage."""
    if (error.ndim!=4 or error.size(0)<1 or error.shape[1:3]!=(3,2)
            or error.size(-1)<GROUPS or error.size(-1)%GROUPS or error.dtype!=torch.float32
            or energy.shape!=(error.size(0),) or energy.device!=error.device
            or energy.requires_grad or energy.dtype!=torch.float64):
        raise ValueError("Expected eight equal groups of three stereo errors")
    blocks = error.unflatten(-1,(GROUPS,-1)).permute(0,3,1,2,4).flatten(3).double()
    gram = blocks@blocks.transpose(2,3)
    return gram/energy[:,None,None,None]


def statistics(original,truth,dry):
    if (original.ndim!=4 or original.size(0)<1 or original.shape[1:3]!=(4,2)
            or truth.shape!=original.shape or dry.shape!=original[:,0].shape
            or any(t.requires_grad or t.device!=truth.device or t.dtype!=torch.float32
                   for t in (original,truth,dry))):
        raise ValueError("Aligned fixed targets and dry input required")
    energy = dry.double().square().sum((1,2)).clamp_min(MIN_POWER*dry[0].numel())
    return moments(original[:,:3]-truth[:,:3],energy),energy,square_bases(dry)


def overrun(y,truth,prepared,arm):
    if (arm not in ("joint","static") or y.shape!=truth.shape or y.device!=truth.device
            or y.ndim!=4 or y.shape[1:3]!=(4,2) or y.dtype!=torch.float32
            or truth.dtype!=y.dtype or truth.requires_grad):
        raise ValueError("Expected aligned ordinary predictions and one fader penalty")
    old,energy,bases = prepared
    if (old.shape!=(y.size(0),GROUPS,3,3) or old.requires_grad
            or old.dtype!=torch.float64 or old.device!=y.device):
        raise ValueError("Misaligned frozen error statistics")
    changes = moments(y[:,:3]-truth[:,:3],energy)-old
    if arm=="static":
        return worst_extra(changes.sum(1),bases)
    return worst_extra(changes.flatten(0,1),bases).view(-1,GROUPS).sum(1)


def targets(original,truth,dry):
    control = base.targets(original,truth,dry)
    prepared = statistics(original[::2],truth[::2],dry[::2])
    return control,prepared


def objective(y,prepared,arm):
    if arm not in ARMS:
        raise ValueError("Unexpected fader comparison")
    control,stats = prepared
    value,natural,guard = base.objective(y,control,"joint")
    if arm=="local":
        return value,natural,guard
    truth = control[0][0]
    excess = overrun(y[::2],truth[::2],stats,arm)
    extra = WEIGHT*torch.log1p((excess/SCALE).square()).mean().to(y.dtype)
    return value+loss.NATURAL_WEIGHT*extra,natural+extra,guard
