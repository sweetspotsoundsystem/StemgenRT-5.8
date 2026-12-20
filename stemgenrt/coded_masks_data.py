"""Supply physical training remixes with mutually orthogonal source polarities."""
from functools import partial
import torch

from . import coded_masks as model, mask_competition as mask, mask_competition_data as prior
from . import specialist_exchange_stream as stream
from .adaptive_remix_data import (protocol,catalogue,validate,RELEASE,WARM,SAMPLES,LENGTH,DEVICE,
                                  SHARDS,BATCHES,PER_SHARD,verify_parents,require_cuda,load_peers)

SEED = 2026121452
H = model.H
# Each negative pair refers to a source index in Drums, Bass, Vocals, Other.
# Preserving Other in every version also leaves any unlabelled mix discrepancy in place.
CHANGES = ((1,2),(0,2),(0,1))
SIGNS = ((1,1,1,1),*(tuple(-1 if i in pair else 1 for i in range(4)) for pair in CHANGES))
NATURAL_AND_GUARD = (0,1,5,6)
CODED = (0,2,3,4)


def polarities(dry,truth):
    """Invert two sources at once over both history and scoring samples."""
    if (dry.ndim!=2 or dry.shape[0]!=2 or dry.shape[-1]<1 or truth.shape!=(4,*dry.shape)
            or any(t.dtype!=torch.float32 or t.requires_grad or t.device!=dry.device for t in (dry,truth))):
        raise ValueError("Expected one aligned recording and four fixed stems")
    out = torch.stack([dry-2.*(truth[a]+truth[b]) for a,b in CHANGES])
    signs = truth.new_tensor(SIGNS[1:])
    return out,truth[None]*signs[:,:,None,None]


def expand(dry,truth):
    """Append three remixes to the original recording and its isolation control."""
    if (dry.ndim!=3 or dry.shape[:2]!=(2,2) or truth.shape!=(2,4,*dry.shape[1:])):
        raise ValueError("Expected a matched recording and isolation control")
    x,y = polarities(dry[0],truth[0])
    return torch.cat((dry,x)),torch.cat((truth,y))


@torch.no_grad()
def capture(p,peers,dry,truth):
    require_cuda(p)
    count = dry.size(0)
    if (torch.is_inference_mode_enabled() or count not in (2,5) or dry.shape!=(count,2,LENGTH)
            or truth.shape!=(count,4,2,LENGTH) or dry.device!=DEVICE or truth.device!=DEVICE):
        raise ValueError("Expected five CUDA isolation views or two CUDA deck views")
    rows = prior._cache(peers,dry,truth,WARM,lambda:require_cuda(p))
    prior.check(rows,count,expected=count)
    return rows


prepare = partial(prior.prepare,capture_fn=capture,expand=expand)


def predict(peers,rows,adapter=None):
    masks,spectrum,wave,dry = rows[:3],rows[3],rows[4],rows[5]
    if adapter is not None:
        masks = adapter(masks,mask.stereo(spectrum),model.gates(masks,spectrum))
    zeros = dry.new_zeros((dry.size(0),1,2,H))
    out,_ = stream.synthesize(peers,mask.tensors(masks),spectrum,wave,(zeros,)*3)
    return stream.combine(dry,[v[...,H:] for v in out])
