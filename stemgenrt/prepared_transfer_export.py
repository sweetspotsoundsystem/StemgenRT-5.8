"""Write the centered protected transfer for the C++17 file-deck example."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from . import guarded_remix as model, guarded_remix_export as saved
from ._export.helpers import model_state_sha256, sha

TAG = b"SGRT-PROTECTED1\n"
COUNT = 19384 + 2048 + 128 * 3 + 512


def export_bytes(net):
    """Store input-major weights, biases, the periodic window, positions and taper."""
    if type(net) is not model.GuardedRemix or net.arm != "joint":
        raise ValueError("Expected a centered file model with both projections")
    geometry = model.inspect_adapter(net, "joint")
    if (geometry["parameters"] != 19384 or geometry["alignment_samples"] != 3072
            or geometry["additional_state_floats"] != 135177 or geometry["offsets"] != list(range(-3, 4))):
        raise ValueError("The file model and native layout differ")
    before = model_state_sha256(net)
    values = [v for layer in net.layers for v in (layer.weight.t(), layer.bias)]
    values += [net.window, net.coordinates, net.taper]
    if any(t.dtype != torch.float32 or not torch.isfinite(t).all() for t in values):
        raise ValueError("Expected finite FP32 values")
    data = TAG + b"".join(t.detach().cpu().numpy().astype("<f4", copy=False).tobytes(order="C")
                          for t in values)
    if len(data) != len(TAG) + 4 * COUNT or before != model_state_sha256(net):
        raise ValueError("The file model changed during export")
    info = dict(schema="protected-transfer-v1", model_sha256=before,
                sha256=hashlib.sha256(data).hexdigest(), bytes=len(data), arm="joint",
                first_stage=saved.RELEASE, sample_rate=model.RATE, step=model.STEP,
                states=list(model.STATES), shapes=[list(s) for s in model.SHAPES],
                delay=model.DELAY, input_samples=geometry["group_one_required_samples"],
                real_time_qualified=False, file_only=True)
    return data, info


def export(net, destination):
    data, info = export_bytes(net)
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)
    if sha(path) != info["sha256"]:
        raise OSError("Failed to verify the new transfer file")
    return info


def main():
    from .peer_readout_training import read
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plan", required=True, type=Path)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--endpoint-sha256", required=True)
    cli.add_argument("--destination", required=True, type=Path)
    args = cli.parse_args()
    folder = args.plan.resolve().parent / "records"
    if sha(args.plan) != args.sha256 or sha(folder / "endpoint.json") != args.endpoint_sha256:
        raise ValueError("Mismatched plan or training receipt")
    net = saved.load_fitted(read(args.plan), folder, args.sha256, "joint")
    receipt = export(net, args.destination)
    print(json.dumps(dict(receipt, plan_sha256=args.sha256, endpoint_sha256=args.endpoint_sha256),
                     sort_keys=True))


if __name__ == "__main__":
    main()
