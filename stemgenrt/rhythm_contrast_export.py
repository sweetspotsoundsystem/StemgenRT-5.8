"""Experimental FP32 export of the frozen adaptive filters and final transfer."""
import json
from pathlib import Path

from . import rhythm_contrast as link
from .specialist_exchange_export import export_adapter
from ._export.helpers import sha


def export_fp32(model,destination):
    return export_adapter(model,destination,model_type=link.StreamingContrast,
                          inspect=link.inspect_adapter,render=link.render,
                          schema="experimental-rhythm-contrast-fp32-v1")


def load_fitted(p,folder,h,arm):
    """Recreate the selected final model for inference. No optimizer or data loading."""
    from . import checkpoint, rhythm_contrast_training as train
    if (arm not in link.ARMS or p["schema"]!=link.SCHEMA or p["parent_hashes"]!=train.data.RELEASE
            or p["training"]!=train.TRAINING or p["objective"]["primary"]!="joint"):
        raise ValueError("Unknown model or mismatched method")
    peers = {k:checkpoint.load_model(p["models"][k]["path"],expected_sha256=p["models"][k]["sha256"],
                role="ema",device="cpu") for k in link.SOURCES}
    train.data.verify_parents(peers)
    return link.StreamingContrast(peers,train.compose(p,folder,h,"cpu")[arm])


def main():
    import argparse
    from .peer_readout_training import read
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plan",required=True,type=Path)
    cli.add_argument("--sha256",required=True)
    cli.add_argument("--endpoint-sha256",required=True)
    cli.add_argument("--arm",choices=link.ARMS,required=True)
    cli.add_argument("--destination",required=True,type=Path)
    args = cli.parse_args()
    records = args.plan.resolve().parent/"records"
    if sha(args.plan)!=args.sha256 or sha(records/"endpoint.json")!=args.endpoint_sha256:
        raise ValueError("Mismatched plan or training receipt")
    m = load_fitted(read(args.plan),records,args.sha256,args.arm)
    written = export_fp32(m,args.destination)
    print(json.dumps(written,sort_keys=True))


if __name__=="__main__":
    main()
