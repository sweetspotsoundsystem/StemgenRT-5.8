"""Multi-head attention along frequency on a single deck and analysis frame."""
import math

import torch

from .window_remix import WIDTH
from .window_spectrum import BANDS

HEADS, DEPTH = 2,6
CHANNELS = HEADS*DEPTH
RADIUS, FLOOR = 4,1.e-4
DENSE = ((WIDTH,CHANNELS),)*3+((CHANNELS,WIDTH),)


def constants():
    """A real Fourier embedding makes each band's fixed address distinct."""
    index = torch.arange(BANDS,dtype=torch.float64)
    tones = torch.arange(1,WIDTH//2+1,dtype=torch.float64)
    angle = (2.*math.pi/BANDS)*index[:,None]*tones
    labels = torch.cat((torch.sin(angle),torch.cos(angle)),dim=-1).float()
    allowed = (index[:,None]-index).abs()<=RADIUS
    return dict(positions=labels,nearby=allowed)


def normalize(x):
    return x/torch.sqrt(x.square().mean(-1,keepdim=True)+FLOOR)


def split(x):
    """Only positions from the same example, frame and head may exchange information."""
    return x.reshape(*x.shape[:-1],HEADS,DEPTH).transpose(-3,-2)


def distribution(q,k,nearby):
    scores = torch.matmul(q,k.transpose(-2,-1))*(DEPTH**-.5)
    if nearby is not None:
        scores = scores.masked_fill(~nearby,torch.finfo(torch.float32).min)
    return torch.softmax(scores,dim=-1)


def read(x,layers,arm,positions,nearby):
    """For the frequency-only control the values still depend on the current signals."""
    if not torch.jit.is_tracing():
        if (arm not in ("local","joint","fixed") or x.ndim!=4 or min(x.shape)<1
                or x.shape[-2:]!=(BANDS,WIDTH) or x.dtype!=torch.float32
                or positions.shape!=(BANDS,WIDTH) or positions.device!=x.device
                or positions.dtype!=x.dtype or nearby.shape!=(BANDS,BANDS)
                or nearby.dtype!=torch.bool or nearby.device!=x.device or len(layers)!=4):
            raise ValueError("Need one feature vector per band and valid frequency controls")
    query,key,value,projection = layers
    z = normalize(x)
    # Expand before both projections so all arms have the same training geometry.
    route = normalize(positions)[None,None].expand_as(z) if arm=="fixed" else z
    q,k,v = split(query(route)),split(key(route)),split(value(z))
    weights = distribution(q,k,nearby if arm=="local" else None)
    received = torch.matmul(weights,v).transpose(-3,-2).flatten(-2)
    return x+projection(received)
