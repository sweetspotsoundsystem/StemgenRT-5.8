"""Export one causal hop of the constrained Drums and residual Other branch."""
import argparse
import json
from pathlib import Path

from . import protected_drums as model
from .protected_drums_training import load_protected
from .specialist_exchange_export import export_adapter


def export_fp32(net,destination):
    return export_adapter(net,destination,model_type=model.ProtectedDrums,
                          inspect=model.inspect_adapter,render=model.render,
                          schema="experimental-protected-drums-fp32-v1")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--band-plan",type=Path,required=True)
    parser.add_argument("--sha256",required=True)
    parser.add_argument("--endpoint-sha256",required=True)
    parser.add_argument("--destination",type=Path,required=True)
    args = parser.parse_args()
    net = load_protected(args.band_plan,args.sha256,args.endpoint_sha256)
    print(json.dumps(export_fp32(net,args.destination),sort_keys=True))


if __name__=="__main__":
    main()
