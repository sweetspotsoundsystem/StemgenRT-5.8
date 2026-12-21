"""Training-only reference proportions for conditional waveform corrections."""
import torch

from . import adaptive_remix_training as remix
from . import specialist_exchange_objective as audio
from . import occupancy_remix as model
from .specialist_exchange_training import SupervisedPrediction

H = model.H
WEIGHT = .10
ZONE = .08
FLOOR = 1.e-12


@torch.no_grad()
def labels(truth,dry):
    """Soft labels at the two ends of the target and complement power ratio."""
    if (truth.ndim!=4 or truth.size(0)<1 or truth.shape[1:3]!=(4,2)
            or truth.size(-1)<H or truth.size(-1)%H or dry.shape!=truth[:,0].shape
            or any(x.dtype!=torch.float32 or x.requires_grad or x.device!=dry.device for x in (dry,truth))):
        raise ValueError("Expected aligned float32 foregrounds and dry input")
    def energy(x):
        return model.frames(x).square().mean((-1,-2))
    target = truth[:,:3]
    active = energy(target)
    rest = energy(dry[:,None]-target)
    total = active+rest
    def extreme(x):
        part = (1.-x/(total.clamp_min(FLOOR)*ZONE)).clamp_min(0.).square()
        return torch.where(total>FLOOR,part,torch.zeros_like(part))
    absent,solo = extreme(active),extreme(rest)
    return torch.stack((absent,1.-absent-solo,solo),dim=-1)


def targets(original,truth,dry):
    return remix.targets(original,truth,dry),labels(truth,dry)


def objective(prediction,prepared,arm):
    if not isinstance(prediction,SupervisedPrediction) or arm not in model.ARMS:
        raise ValueError("A waveform and per-hop logits are required")
    main,q = prepared
    p,y = prediction.messages,prediction.waveform
    shape = (y.size(0),y.size(-1)//H,3,3)
    if (p.shape!=shape or q.shape!=shape or q.requires_grad or p.dtype!=y.dtype or q.dtype!=y.dtype
            or p.device!=y.device or q.device!=y.device or shape[1]<1):
        raise ValueError("Incorrect shape or type for the occupancy target")
    result = audio.objective(y,main)
    if arm=="latent":
        return result
    _,natural,control = result
    error = -(p.log_softmax(-1)*q).sum(-1).mean((1,2))
    natural = natural+WEIGHT*error[::2].mean()
    control = control+WEIGHT*error[1::2].mean()
    w = audio.NATURAL_WEIGHT
    return w*natural+(1.-w)*control,natural,control
