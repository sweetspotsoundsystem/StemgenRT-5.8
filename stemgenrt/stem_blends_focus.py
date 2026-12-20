"""Exercise one exposed instrument on every step, from training audio only."""
import torch

from . import stem_blends as task


LEVELS=(0.,10.**(-24./20.))
WEIGHT=.15
FLOOR=.001


def assignment(step):
    """Rotate through all exposures independently of the two mixing arms."""
    if type(step) is not int or not 1<=step<=task.STEPS:
        raise ValueError("Invalid exposure step")
    group,slot=divmod(step-1,4)
    return task.order(group,"exposure")[slot],LEVELS[group%2]


def example(x,y,step,pre):
    """Use the more energetic labelled instance in the two ordinary passages.

    Measure energy on the supervised crop only. Apply the same fixed level
    to the complete pre-roll. Neither the choice nor the gain is sent to
    the separator. Always keep both stereo channels at the same gain.
    """
    if (x.ndim!=3 or x.shape[:2]!=(2,2) or y.shape!=(2,4,2,x.size(-1))
            or x.device!=y.device or x.dtype!=y.dtype or x.dtype not in (torch.float32,torch.float64)
            or x.requires_grad or y.requires_grad or type(pre) is not int or x.size(-1)%task.HOP
            or pre%task.HOP or not 0<=pre<x.size(-1)):
        raise ValueError("Two complete stereo recordings with fixed labels required")
    j,level=assignment(step)
    power=y[:,j,:,pre:].double().square().sum((1,2))
    index=(power[1]>power[0]).long().reshape(1)
    clean=y.index_select(0,index)
    anchor=clean[:,j]
    dry=anchor+level*(x.index_select(0,index)-anchor)
    truth=clean*level
    truth[:,j]=anchor
    return dry,truth,index


def objective(estimate,target,role):
    """Emphasize errors that remain large relative to the exposed signal."""
    if (estimate.ndim!=4 or estimate.shape[:3]!=(1,4,2) or not estimate.size(-1)
            or type(role) is not int or not 0<=role<4 or target.requires_grad
            or target.shape!=estimate.shape or target.dtype!=estimate.dtype
            or estimate.dtype not in (torch.float32,torch.float64) or target.device!=estimate.device):
        raise ValueError("An aligned four-source estimate and a known training reference are required")
    power=target.square().mean((0,2,3))
    scale=power[role]+FLOOR*power.sum()
    err=(estimate-target).square().mean((0,2,3))
    # When the requested source is absent from both songs the existing
    # physical controls still apply, but this extra example gets no weight.
    active=(power[role]>torch.maximum(FLOOR*power.sum(),power.new_tensor(1.e-10)))
    return torch.log1p(32.*(.5*err[role]+.5*err.sum())/scale.clamp_min(1.e-10))*active
