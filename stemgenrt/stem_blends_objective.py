"""Supervise both mixtures and penalize a change of source assignment with context."""
import torch

from . import stem_blends as task

FLOOR = .01
WEIGHT = .45
CONSISTENCY = .25


def pair_power(x):
    return x.square().mean((0,2,3))


def terms(ordinary,estimates,original,target,dry,step,arm):
    """Use one common scale per source over the pair.

    Rotate original estimates into the new context. An exact separator would
    produce that rotation for the two remixes. Direct reference supervision
    prevents consistency alone from rewarding a constant decomposition.
    """
    shape=ordinary.shape
    if (ordinary.ndim!=4 or shape[:3]!=(2,4,2) or shape[-1]<1 or any(
            value.shape!=shape for value in (estimates,original,target))
            or dry.shape!=ordinary[:,0].shape or any(z.requires_grad for z in (original,target,dry))
            or ordinary.dtype not in (torch.float32,torch.float64)
            or any(z.device!=ordinary.device or z.dtype!=ordinary.dtype for z in (estimates,original,target,dry))):
        raise ValueError("Expected two ordinary and two transformed four-source estimates")
    c,s=task.coefficients(step,arm,ordinary)
    prediction=task.rotate(ordinary,c,s)
    scale=(pair_power(original)+FLOOR*dry.square().mean()).clamp_min(1.e-10)
    supervised=torch.log1p(4.*pair_power(estimates-target)/scale).mean()
    consistency=torch.log1p(4.*pair_power(estimates-prediction)/scale).mean()
    return supervised,consistency


def objective(*args):
    direct,delta=terms(*args)
    return (1.-CONSISTENCY)*direct+CONSISTENCY*delta
