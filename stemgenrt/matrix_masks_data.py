"""Reuse cached fixed complex masks and one aligned physical stereo spectrum."""
from . import matrix_masks as model, mask_competition as mask, mask_competition_data as prior
from . import specialist_exchange_stream as stream
from .adaptive_remix_data import (protocol,catalogue,validate,RELEASE,WARM,SAMPLES,LENGTH,DEVICE,
                                  SHARDS,BATCHES,PER_SHARD,verify_parents,require_cuda,load_peers)

SEED = 2026121453
H = model.H
prepare = prior.prepare
capture = prior.capture


def predict(peers,rows,adapter=None):
    masks,spectrum,wave,dry = rows[:3],rows[3],rows[4],rows[5]
    stereo = mask.tensors(masks) if adapter is None else adapter(masks,*model.evidence(masks,spectrum))
    zeros = dry.new_zeros((dry.size(0),1,2,H))
    out,_ = stream.synthesize(peers,stereo,spectrum,wave,(zeros,)*3)
    return stream.combine(dry,[v[...,H:] for v in out])
