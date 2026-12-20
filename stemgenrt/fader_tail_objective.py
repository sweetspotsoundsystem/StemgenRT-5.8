"""Training only. Keep a nonvanishing gradient for severe increases in remix error."""
import torch
from torch.nn import functional as F

from . import moving_fader_objective as risk

ARMS = ("local","joint","log")
GROUPS,MIN_POWER = risk.GROUPS,risk.MIN_POWER
WEIGHT,LOG_SCALE = risk.WEIGHT,risk.SCALE
FREE,WIDTH = .001,.005
targets = risk.targets


def penalty(excess):
    """One value per dry passage after eight independent worst gain choices."""
    if excess.ndim!=1 or excess.numel()<1 or excess.dtype!=torch.float64:
        raise ValueError("Expected the vector of relative error increases in double precision")
    scaled = (excess-FREE).clamp_min(0.)/WIDTH
    return WEIGHT*F.smooth_l1_loss(scaled,torch.zeros_like(scaled),beta=1.,reduction="none")


def objective(y,prepared,arm):
    """Match the previous strict and logarithmic losses exactly on identical estimates."""
    if arm not in ARMS:
        raise ValueError("Unknown fader loss")
    if arm!="joint":
        return risk.objective(y,prepared,"local" if arm=="local" else "joint")
    control,stats = prepared
    value,natural,guard = risk.base.objective(y,control,"joint")
    truth = control[0][0]
    excess = risk.overrun(y[::2],truth[::2],stats,"joint")
    extra = penalty(excess).mean().to(y.dtype)
    return value+risk.loss.NATURAL_WEIGHT*extra,natural+extra,guard
