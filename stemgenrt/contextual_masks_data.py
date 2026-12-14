"""Cache the exact pre-synthesis masks and their corresponding recurrent descriptors."""
from functools import partial
import torch

from . import contextual_masks as model, mask_competition as mask
from . import specialist_exchange_data as base, specialist_exchange_stream as stream
from . import mask_competition_data as prior
from .adaptive_remix_data import (protocol,catalogue,validate,RELEASE,WARM,SAMPLES,LENGTH,DEVICE,
                                  SHARDS,BATCHES,PER_SHARD,verify_parents,require_cuda,load_peers)

SEED = 2026121450
H = model.H


def _cache(peers,dry,truth,start,guard):
    rows = base._capture(peers,dry,truth,start,guard)
    spectrum,wave,dry,truth = rows[3:]
    size = spectrum.size(2)
    features = tuple(v[:,-size:].contiguous() for v in rows[:3])
    masks = tuple(x.contiguous() for x in mask.vectors(mask.decode(peers,features)))
    # Each retained feature begins at the frame needed for the first overlap.
    return (*masks,spectrum.contiguous(),wave.contiguous(),*features,dry.contiguous(),truth.contiguous())


def check(rows,batch):
    if len(rows)!=10:
        raise ArithmeticError("Expected three masks, spectrum, waveform, descriptors, audio and targets")
    prior.check((*rows[:5],*rows[8:]),batch)
    for item,n,w in zip(rows[5:8],model.bands.BANDS,model.bands.WIDTHS,strict=True):
        if (item.shape!=(batch,SAMPLES//H+1,n,w) or item.dtype!=torch.float32
                or item.device!=DEVICE or item.requires_grad or item.is_inference()
                or not item.is_contiguous() or not torch.isfinite(item).all()):
            raise ArithmeticError("Invalid recurrent descriptors in the mask cache")


@torch.no_grad()
def capture(p,peers,dry,truth):
    require_cuda(p)
    if (torch.is_inference_mode_enabled() or dry.shape!=(2,2,LENGTH)
            or truth.shape!=(2,4,2,LENGTH) or dry.device!=DEVICE or truth.device!=DEVICE):
        raise ValueError("Two complete GPU training excerpts required")
    rows = _cache(peers,dry,truth,WARM,lambda:require_cuda(p))
    check(rows,2)
    return rows


prepare = partial(prior.prepare,capture_fn=capture)


def predict(peers,rows,adapter=None):
    masks,spectrum,wave,features,dry = rows[:3],rows[3],rows[4],rows[5:8],rows[8]
    if adapter is not None:
        masks = adapter(masks,mask.stereo(spectrum),features,model.gates(masks,spectrum))
    zeros = dry.new_zeros((dry.size(0),1,2,H))
    out,_ = stream.synthesize(peers,mask.tensors(masks),spectrum,wave,(zeros,)*3)
    return stream.combine(dry,[v[...,H:] for v in out])
