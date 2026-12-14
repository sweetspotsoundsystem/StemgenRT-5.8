"""Training-only response loss for coded remixes.

The four-view transform is orthogonal up to a factor of two. Equal weights
are equivalent to the average waveform error on the four individual remixes.
The joint and local arms upweight the off-diagonal Drums/Bass and Vocals/Other
terms. For a nonlinear separator those terms also contain interactions.
"""
import torch

from . import coded_masks as model, coded_masks_data as data
from . import specialist_exchange_objective as base
from . import adaptive_remix_training as isolation

WEIGHT = 6.
PORTION = .45
PARTNER = (1,0,3,2)


def select(x,indices):
    return torch.stack([x[i] for i in indices])


def unpack(residual):
    """Return a [polarity column, output, stereo, sample] response matrix."""
    if (residual.ndim!=4 or residual.shape[:3]!=(4,4,2) or residual.size(-1)<1
            or residual.dtype!=torch.float32):
        raise ValueError("Expected four stereo errors for each of the four stems")
    a,b,c,d = residual.unbind()
    p,q,r,s = a+b,a-b,c+d,c-d
    return torch.stack((p-r,q+s,q-s,p+r))*.25


def costs(residual):
    """Return weighted and uniform energies for each output."""
    power = base.power(unpack(residual))
    extra = torch.stack([power[i,j] for j,i in enumerate(PARTNER)])
    uniform = power.sum(0)
    return (uniform+(WEIGHT-1.)*extra)/((WEIGHT+3.)*.25),uniform


def targets(original,truth,dry):
    """Check ordering against the physical edits before computing reference scales."""
    if (original.ndim!=4 or original.shape[:3]!=(7,4,2) or truth.shape!=original.shape
            or dry.shape!=(7,2,original.size(-1)) or any(t.dtype!=torch.float32 or
                t.device!=dry.device or t.requires_grad for t in (original,truth,dry))):
        raise ValueError("Expected the seven aligned training views")
    remixes,sources = data.polarities(dry[0],truth[0])
    if not torch.equal(dry[2:5],remixes) or not torch.equal(truth[2:5],sources):
        raise ValueError("Invalid source signs or view order")
    matched = isolation.targets(*(select(t,data.NATURAL_AND_GUARD) for t in (original,truth,dry)))
    reference = select(truth,data.CODED)
    original_error = select(original,data.CODED)-reference
    floor = base.FLOOR*base.power(select(dry,data.CODED)).mean()
    scales = tuple((p+floor).clamp_min(1.e-12) for p in costs(original_error))
    return matched,reference,scales


def objective(y,prepared,arm):
    matched,reference,scales = prepared
    if (arm not in model.ARMS or y.shape!=(7,*reference.shape[1:]) or y.device!=reference.device
            or y.dtype!=reference.dtype):
        raise ValueError("Invalid coded objective arm or prediction")
    _,ordinary,guard = base.objective(select(y,data.NATURAL_AND_GUARD),matched)
    chosen = int(arm=="uniform")
    value = costs(select(y,data.CODED)-reference)[chosen]
    response = torch.log1p(4.*value/scales[chosen]).mean()
    music = (1.-PORTION)*ordinary+PORTION*response
    return base.NATURAL_WEIGHT*music+(1.-base.NATURAL_WEIGHT)*guard,music,guard
