"""Training-only error shares for the four dynamic filter proposals."""
import torch

from . import adaptive_remix_training as remix
from . import specialist_exchange_objective as audio
from . import allocation_remix as model
from .specialist_exchange_training import SupervisedPrediction


H = model.H
WEIGHT = .5
RIDGE = .0001
ABSOLUTE = 1.e-12


@torch.no_grad()
def labels(original,truth,dry):
    """Error energy by stem in each mode over the support of a filter coefficient."""
    if (original.ndim!=4 or original.size(0)<1 or original.shape[1:3]!=(4,2)
            or original.size(-1)<2*H or original.size(-1)%H or original.shape!=truth.shape
            or dry.shape!=original[:,0].shape or any(x.dtype!=torch.float32 or x.requires_grad
                or x.device!=dry.device for x in (dry,original,truth))):
        raise ValueError("Expected fixed aligned stereo references for two or more complete hops")
    left,right = (truth-original).unbind(2)
    error = .5*torch.stack((left+right,left-right),dim=2)
    w = model.taper().to(dry.device)
    support = torch.cat((w,1.-w))/H
    def energy(t):
        return (t.unfold(-1,2*H,H).square()*support).sum(-1)
    level = energy(dry).mean(1)
    power = energy(error).permute(0,3,2,1)
    power = power+RIDGE*level[:,:,None,None]+ABSOLUTE
    return power/power.sum(-1,keepdim=True)


def targets(original,truth,dry):
    return remix.targets(original,truth,dry),labels(original,truth,dry)


def objective(prediction,prepared,arm):
    if not isinstance(prediction,SupervisedPrediction) or arm not in model.ARMS:
        raise ValueError("A waveform and predicted error shares are required")
    main,q = prepared
    p,y = prediction.messages,prediction.waveform
    shape = (y.size(0),y.size(-1)//H-1,2,4)
    if (p.shape!=shape or q.shape!=shape or q.requires_grad or p.dtype!=y.dtype or q.dtype!=y.dtype
            or p.device!=y.device or q.device!=y.device or shape[1]<1):
        raise ValueError("Missing or misaligned shares")
    _,natural,control = audio.objective(y,main)
    error = (p-q).square().sum(-1).mean((1,2))
    natural = natural+WEIGHT*error[::2].mean()
    control = control+WEIGHT*error[1::2].mean()
    w = audio.NATURAL_WEIGHT
    return w*natural+(1.-w)*control,natural,control
