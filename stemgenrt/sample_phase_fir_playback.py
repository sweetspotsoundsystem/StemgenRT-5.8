"""Apply an authenticated FIR endpoint to one native separator pass."""
import argparse
from pathlib import Path

import torch

from . import offline_ensemble_playback as playback, sample_phase_fir as fir, activity_gated_exchange as exchange
from .peer_readout_training import read,sha
from .sample_phase_fir_training import SCHEMA,tensor_hash


def load_correction(endpoint,endpoint_sha256,plan_sha256,arm):
    if sha(endpoint)!=endpoint_sha256:
        raise ValueError("Changed FIR endpoint")
    data=read(endpoint)
    from .activity_gated_exchange_training import SCHEMA as exchange_schema
    formats={SCHEMA:(fir.ARMS,fir.Correction),exchange_schema:(exchange.ARMS,exchange.Exchange)}
    if data["schema"] not in formats or data["plan_sha256"]!=plan_sha256 or data["training_device"]!="cuda:0" or arm not in formats[data["schema"]][0]:
        raise ValueError("FIR endpoint provenance or arm differs")
    record=data["arms"][arm]
    weights=torch.tensor(record["coefficients"],dtype=torch.float64)
    if tensor_hash(weights)!=record["weights_sha256"]:
        raise ValueError("FIR coefficient identity differs")
    return formats[data["schema"]][1](arm,weights.numpy())


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("endpoint","manifest","audio","output"):
        cli.add_argument("--"+key,type=Path,required=True)
    for key in ("endpoint-sha256","manifest-sha256","plan-sha256"):
        cli.add_argument("--"+key,required=True)
    cli.add_argument("--arm",choices=(*fir.ARMS,*exchange.ARMS),required=True)
    a=cli.parse_args()
    torch.set_num_threads(1)
    correction=load_correction(a.endpoint,a.endpoint_sha256,a.plan_sha256,a.arm)
    playback.separate(a.audio,a.output,a.manifest,a.manifest_sha256,correction=correction)


if __name__=="__main__":main()
