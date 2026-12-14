"""Train the original matched message networks and load the protected Drums branch.

The waveform constraint has no learned parameters. Keep the original
three-way loss, optimizer, checkpoints and update order. For a study of
a fixed endpoint, only load_protected is needed.
"""
import argparse
from pathlib import Path
import torch

from . import checkpoint, protected_drums
from . import rhythm_frozen, specialist_exchange as link
from . import specialist_exchange_training as train
from .peer_readout_training import read, record_lock, sha


def fit_family(plan,digest,records):
    """Run a fresh or resumed fit using the registered band experiment and its GPU."""
    p = read(plan)
    train.require_cuda(p)
    if records.resolve()!=plan.resolve().parent/"records":
        raise ValueError("Use the registered output directory")
    rhythm_frozen.configure_gpu(p)
    train.binding(p,plan,digest)
    if p["primary"]!="current" or p["arms"]!=list(link.ARMS) or p["models_frozen"] is not True:
        raise ValueError("The joint messages require the original three matching arms")
    with record_lock(records/"run.lock"):
        if (records/"endpoint.json").exists():
            raise ValueError("A final training endpoint is already sealed")
        peers = train.data.load_peers(p)
        train.fit(p,digest,records,peers)
        train.data.verify_parents(peers)
        train.require_cuda(p)


def load_protected(plan,digest,endpoint_digest):
    """Read an authenticated final EMA without training or reading music."""
    plan = Path(plan)
    records = plan.resolve().parent/"records"
    if sha(plan)!=digest or sha(records/"endpoint.json")!=endpoint_digest:
        raise ValueError("The plan or fitted endpoint changed")
    p = read(plan)
    if (any(p.get(k)!=v for k,v in train.CONFIG.items()) or p["training"]!=train.TRAINING
            or p["parent_hashes"]!=train.data.RELEASE):
        raise ValueError("Only the fitted matched communication study is supported")
    with torch.random.fork_rng(devices=[]):
        peers = {k:checkpoint.load_model(p["models"][k]["path"],expected_sha256=p["models"][k]["sha256"],
                    role="ema",device="cpu") for k in link.SOURCES}
        train.data.verify_parents(peers)
        joint = train.load_adapters(records,digest,"cpu")["current"]
        return protected_drums.ProtectedDrums(peers,joint)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--band-plan",type=Path,required=True)
    parser.add_argument("--sha256",required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    fit_family(args.band_plan,args.sha256,args.output)


if __name__=="__main__":
    main()
