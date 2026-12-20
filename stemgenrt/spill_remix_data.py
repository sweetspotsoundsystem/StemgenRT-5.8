"""Use the adaptive stereo filter cache with an extra supervised training output."""
import torch

from . import adaptive_remix_data as frozen, spill_remix as model
from .specialist_exchange_training import SupervisedPrediction

SEED, H, DEVICE = frozen.SEED,model.H,frozen.DEVICE
RELEASE, base, prior = frozen.RELEASE,frozen.base,frozen.prior
WARM, SAMPLES, LENGTH = frozen.WARM,frozen.SAMPLES,frozen.LENGTH
require_cuda,verify_parents,load_peers = frozen.require_cuda,frozen.verify_parents,frozen.load_peers
SHARDS,BATCHES,PER_SHARD = frozen.SHARDS,frozen.BATCHES,frozen.PER_SHARD
protocol,catalogue,validate = frozen.protocol,frozen.catalogue,frozen.validate
_cache, check, capture, prepare = frozen._cache,frozen.check,frozen.capture,frozen.prepare


def stack_reports(reports):
    return torch.stack([torch.stack(row,dim=2) for row in reports],dim=2)


def predict(peers,rows,adapter=None):
    original,extended,dry = rows[3:6]
    if adapter is None:
        return original[...,H:]
    weights,reports = adapter.exchange(rows[:3],extended,original)
    waveform = model.apply_filters(dry,original[...,H:],original[...,:H],weights,adapter.window)
    messages = stack_reports(reports)
    # Discard the cached preceding hop and both incomplete training boundaries.
    return SupervisedPrediction(waveform,messages[:,2:-1])
