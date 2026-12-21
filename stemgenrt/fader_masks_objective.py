"""Training-only relative error of every static mix of the four stem faders.

Each residual is a combination of three errors because Other is the
physical complement. Centering the four faders produces the unique
minimum-norm representative for a given set of three contrasts.
"""
import torch

from . import specialist_exchange_objective as base
from . import fader_masks as model
from . import adaptive_remix_training as isolation

PORTION = .55
SWAP = .4
RIDGE = .0003
ABSOLUTE = 1.e-12
ORDER = 4


def gram(x):
    """One symmetric 3 by 3 mean inner-product matrix per stereo example."""
    if (x.ndim!=4 or x.shape[1:3]!=(3,2) or x.size(0)<1 or x.size(-1)<1
            or x.dtype not in (torch.float32,torch.float64)):
        raise ValueError("Expected three aligned stereo errors")
    flat = x.double().flatten(2)
    return torch.bmm(flat,flat.transpose(1,2))/flat.size(-1)


def centered(v):
    """Quadratic penalty whose value is the sum of four squared centered gains."""
    if v.ndim!=1 or not v.numel() or v.dtype!=torch.float64 or v.requires_grad:
        raise ValueError("Expected fixed dry power")
    eye = torch.eye(3,device=v.device,dtype=v.dtype)
    return (RIDGE*v+ABSOLUTE)[:,None,None]*(eye-.25)


def inverse_factor(x):
    """Inverse of the lower Cholesky factor of a fixed positive definite matrix.

    This explicit 3 by 3 expression keeps the triangular solve on the device.
    Invalid pivots propagate into the finite loss check before the optimizer.
    """
    if x.ndim!=3 or x.shape[1:]!=(3,3) or x.dtype!=torch.float64 or x.requires_grad:
        raise ValueError("Expected fixed regularized release matrices")
    a = x[:,0,0].sqrt()
    b = x[:,1,0]/a
    c = (x[:,1,1]-b.square()).sqrt()
    d = x[:,2,0]/a
    e = (x[:,2,1]-d*b)/c
    f = (x[:,2,2]-d.square()-e.square()).sqrt()
    ia,ic,h = a.reciprocal(),c.reciprocal(),f.reciprocal()
    z = torch.zeros_like(a)
    return torch.stack((ia,z,z,-b*ia*ic,ic,z,(b*e*ic-d)*ia*h,-e*ic*h,h),1).reshape(-1,3,3)


def relative(error,factor):
    """Whitened error energies for each deck and a swap between the two artists."""
    if (error.ndim!=4 or error.shape[:3]!=(2,3,2) or error.size(-1)<1
            or error.dtype not in (torch.float32,torch.float64) or factor.shape!=(3,3,3)
            or factor.dtype!=torch.float64 or factor.device!=error.device or factor.requires_grad):
        raise ValueError("Unmatched error sequence and release factors")
    y = error.double()
    cov = gram(torch.cat((y,y[:1]-y[1:])))
    z = factor@cov@factor.transpose(1,2)
    return .5*(z+z.transpose(1,2))


def penalty(matrix,order):
    """Use the first or fourth power mean of the three generalized eigenvalues."""
    if (type(order) is not int or order not in (1,ORDER) or matrix.ndim!=3
            or matrix.shape[1:]!=(3,3) or matrix.dtype!=torch.float64):
        raise ValueError("Invalid mixer loss")
    if order==1:
        avg = torch.diagonal(matrix,dim1=-2,dim2=-1).mean(-1)
    else:
        # Tr(A^4) = ||A^2||_F^2 for a symmetric A. No eigengap is required.
        fourth = (matrix@matrix).square().sum((1,2))/3.
        avg = (fourth+1.e-32).sqrt().sqrt()-1.e-8
    return torch.log1p(4.*avg.clamp_min(0.))


def targets(original,truth,dry):
    """Prepare the shared physical controls and the two-artist release covariance."""
    if original.ndim!=4 or original.shape[:3]!=(4,4,2):
        raise ValueError("Expected ordinary and control pairs from two artists")
    standard = isolation.targets(original,truth,dry)
    y = original[::2,:3].double()-truth[::2,:3].double()
    dry_energy = base.power(dry[::2].double())
    energy = torch.cat((dry_energy,dry_energy.sum().view(1)))
    cov = gram(torch.cat((y,y[:1]-y[1:])))
    return standard,inverse_factor(cov+centered(energy))


def objective(y,prepared,arm):
    standard,factor = prepared
    if arm not in model.ARMS:
        raise ValueError("Unexpected mixer training arm")
    _,ordinary,guard = base.objective(y,standard)
    residual = y[::2,:3].double()-standard[0][::2,:3].double()
    energy = relative(residual,factor)
    loss = penalty(energy,1 if arm=="trace" else ORDER)
    cost = ((1.-SWAP)*loss[:2].mean()+SWAP*loss[2]).to(y.dtype)
    music = (1.-PORTION)*ordinary+PORTION*cost
    return base.NATURAL_WEIGHT*music+(1.-base.NATURAL_WEIGHT)*guard,music,guard
