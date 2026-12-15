"""Use the same unmodified stereo mask cache as the original competition."""
from . import mask_competition_data as prior
from . import fader_masks as model
from .coded_masks_data import predict
from .adaptive_remix_data import (protocol,catalogue,validate,RELEASE,WARM,SAMPLES,LENGTH,DEVICE,
                                  SHARDS,BATCHES,PER_SHARD,verify_parents,require_cuda,load_peers)

SEED = 2026121454
H = model.H
prepare = prior.prepare
capture = prior.capture
