"""Render physical four-stem WAVs with one fitted same-song backing transfer."""
import argparse
from pathlib import Path
import torch

from . import offline_ensemble_playback, repeated_backing_vocals as fusion,rate_shift_ensemble as released_engine
from .peer_readout_training import read,sha
from .repeated_backing_training import SCHEMA,tensor_hash


def load_weights(path,digest,plan_digest,arm):
    if sha(path)!=digest:
        raise ValueError("Changed backing-transfer endpoint")
    spec=read(path)
    if spec["schema"]!=SCHEMA or spec["plan_sha256"]!=plan_digest or spec["training_device"]!="cuda:0" or arm not in fusion.ARMS:
        raise ValueError("Incompatible backing-transfer source")
    ref=spec["arms"][arm];theta=torch.tensor(ref["coefficients"],dtype=torch.float64)
    if theta.shape!=(6,) or not torch.isfinite(theta).all() or torch.any((theta<0)|(theta>1)) or tensor_hash(theta)!=ref["weights_sha256"]:
        raise ValueError("Invalid backing-transfer gains")
    return theta.numpy()


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("audio","output","manifest","endpoint"):cli.add_argument("--"+key,type=Path,required=True)
    for key in ("manifest-sha256","endpoint-sha256","plan-sha256"):cli.add_argument("--"+key,required=True)
    cli.add_argument("--arm",choices=fusion.ARMS,required=True);a=cli.parse_args()
    torch.set_num_threads(1)
    weights=load_weights(a.endpoint,a.endpoint_sha256,a.plan_sha256,a.arm)
    def render(wave,separator):
        base=released_engine.offline_views(wave,separator,("offset",))["offset"]
        return fusion.render(wave,base,a.arm,weights)
    offline_ensemble_playback.separate(a.audio,a.output,a.manifest,a.manifest_sha256,whole_track=render)


if __name__=="__main__":main()
