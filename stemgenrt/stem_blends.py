"""Training-only complementary blends for pairs of labelled stereo recordings.

Both tracks contribute both channels at the same gain. Every instrument
retains its total energy across the two transformed examples. The output
separator sees each remixed stereo signal independently. No mix settings,
paired streams or labels enter the deployed model.
"""
import hashlib
import math

import torch


SCHEMA = "paired-stem-blends-v1"
ARMS = ("shared","separate")
STEMS = ("drums","bass","vocals","other")
ANGLES = (11.25,33.75,56.25,78.75)
STEPS = 2240
HOP = 128


def order(group,domain):
    def digest(item):
        return hashlib.sha256(f"paired-stem-blends-v1/{group}/{domain}/{item}".encode("ascii")).digest()
    return sorted(range(4),key=digest)


def assignment(step,arm):
    """Balance both rotation signs and all four angles within each eight updates."""
    if type(step) is not int or not 1<=step<=STEPS or arm not in ARMS:
        raise ValueError("Unknown update or blending method")
    group,position = divmod(step-1,4)
    offset = order(group,"time")[position]
    sign = -1 if group%2 else 1
    shifts = order(group,"stems") if arm=="separate" else (0,0,0,0)
    return sign,offset,tuple((offset+v)%4 for v in shifts)


def coefficients(step,arm,like):
    sign,offset,slots = assignment(step,arm)
    angles = [math.radians(ANGLES[index])*sign for index in (*slots,offset)]
    return tuple(like.new_tensor([f(a) for a in angles]).reshape(5,1,1) for f in (math.cos,math.sin))


def rotate(tensor,cosine,sine,*,inverse=False):
    """Apply an orthogonal transformation across songs separately for each source."""
    if (tensor.ndim!=4 or tensor.shape[:3]!=(2,4,2) or tensor.shape[-1]<1 or
            tensor.dtype not in (torch.float32,torch.float64) or type(inverse) is not bool
            or any(x.shape!=(5,1,1) or x.requires_grad or x.device!=tensor.device or x.dtype!=tensor.dtype
                   for x in (cosine,sine))):
        raise ValueError("Expected a pair of four-source stereo tensors and five fixed gains")
    c,s = cosine[:4],sine[:4]
    if inverse:
        s = -s
    first,second = tensor.unbind(0)
    return torch.stack((c*first+s*second,c*second-s*first))


def blend(dry,truth,step,arm):
    """Apply identical assignments throughout pre-roll and the supervised region.

    The small discrepancy between the recorded stereo mix and the labelled
    sum always follows the shared transform. Explicitly pass the linear mix
    through unchanged in the shared arm to avoid resumming labels.
    """
    if (dry.ndim!=3 or dry.shape[:2]!=(2,2) or dry.size(-1)<HOP or dry.size(-1)%HOP
            or truth.shape!=(2,4,2,dry.size(-1)) or dry.device!=truth.device or dry.dtype!=truth.dtype
            or dry.dtype not in (torch.float32,torch.float64) or dry.requires_grad or truth.requires_grad):
        raise ValueError("Expected two complete labelled stereo passages")
    c,s = coefficients(step,arm,dry)
    mixed = rotate(truth,c,s)
    a,b = dry.unbind(0)
    original = torch.stack((c[4]*a+s[4]*b,c[4]*b-s[4]*a))
    if arm=="shared":
        return original,mixed
    uniform = rotate(truth,c[4:].expand_as(c),s[4:].expand_as(s))
    return original+(mixed-uniform).sum(1),mixed
