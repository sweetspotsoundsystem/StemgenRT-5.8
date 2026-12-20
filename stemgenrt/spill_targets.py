"""Training-only references for directed messages about leakage between source estimates."""
import torch
from torch.nn import functional as F

from . import adaptive_remix_training as remix
from . import specialist_exchange_objective as audio
from . import spill_remix as model
from .specialist_exchange_training import SupervisedPrediction

H = model.H
WEIGHT = 2.
RIDGE = .001
ABSOLUTE = 1.e-12


def modes(x):
    left,right = x.unbind(2)
    return .5*torch.stack((left+right,left-right),dim=2)


def windows(x):
    """Take complete two-hop supports with a complete delayed history."""
    return x.unfold(-1,2*H,H)[:,:,:,1:].permute(0,3,2,1,4)


@torch.no_grad()
def labels(original,truth,dry):
    """Signed agreement of each needed change with a particular candidate waveform.

    The case with no foreground is well defined. Never normalize by target power alone.
    The six directed reports have only three distinct targets, with the endpoints of
    each pair always ordered by their source index.
    """
    if (original.ndim!=4 or original.size(0)<1 or original.shape[1:3]!=(4,2)
            or original.size(-1)<3*H or original.size(-1)%H or original.shape!=truth.shape
            or dry.shape!=original[:,0].shape or any(x.dtype!=torch.float32 or x.requires_grad
                or x.device!=dry.device for x in (dry,original,truth))):
        raise ValueError("Expected fixed aligned stereo references for at least three whole hops")
    errors = windows(modes(truth[:,:3]-original[:,:3]))
    signals = modes(original)
    delayed = [signals if lag==0 else F.pad(signals[...,:-lag],(lag,0)) for lag in model.LAGS]
    donors = windows(torch.stack(delayed,dim=2).flatten(1,2))
    taper = model.taper().to(dry.device)
    h = torch.cat((taper,1.-taper))/H
    # power and cross have shape [B,T,mode,recipient,source*lag], up to broadcasting.
    level = (dry.unfold(-1,2*H,H)[:,:,1:].square()*h).sum(-1).mean(1)[:,:,None,None,None]
    power = (errors.square()*h).sum(-1).unsqueeze(-1)+(donors.square()*h).sum(-1).unsqueeze(-2)
    cross = torch.matmul(errors*h,donors.transpose(-1,-2))
    score = (2.*cross/(power+RIDGE*level+ABSOLUTE)).clamp(-1.,1.)
    table = score.unflatten(-1,(4,len(model.LAGS))).permute(0,1,3,4,2,5)
    edges = []
    for a,b in model.PAIRS:
        receivers = torch.stack((table[:,:,a],table[:,:,b]),dim=2)
        columns = torch.stack([receivers[:,:,:,s] for s in (a,b,3)],dim=3)
        edges.append(columns.flatten(2))
    return torch.stack([torch.stack([edges[j] for j in topics],dim=2)
                        for topics in model.TOPICS],dim=2)


def targets(original,truth,dry):
    return remix.targets(original,truth,dry),labels(original,truth,dry)


def objective(prediction,prepared,arm):
    if not isinstance(prediction,SupervisedPrediction) or arm not in model.ARMS:
        raise ValueError("A waveform and predicted reports are required")
    main,reference = prepared
    reports = prediction.messages
    y = prediction.waveform
    expected = (y.size(0),y.size(-1)//H-2,3,2,model.MESSAGE)
    if (reports.shape!=expected or reference.shape!=expected or reference.requires_grad
            or reports.dtype!=y.dtype or reference.dtype!=y.dtype
            or reports.device!=y.device or reference.device!=y.device or expected[1]<1):
        raise ValueError("Missing or misaligned estimates of spill")
    score,natural,guard = audio.objective(y,main)
    if arm=="latent":
        return score,natural,guard
    per_clip = (reports-reference).square().flatten(1).mean(1)
    natural = natural+WEIGHT*per_clip[::2].mean()
    guard = guard+WEIGHT*per_clip[1::2].mean()
    q = audio.NATURAL_WEIGHT
    return q*natural+(1.-q)*guard,natural,guard
