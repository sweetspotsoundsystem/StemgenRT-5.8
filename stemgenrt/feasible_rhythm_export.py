"""Export one trained rhythm guide for use with the existing independent states.

Run after priming the independent models. Feed their returned physical hop,
the aligned dry samples and the last layer of each updated global GRU state,
in Drums/Bass/Vocals order. Reset the guide for each new recording.
Always call feasible_rhythm.finish_hop on the graph result before playback.
Pass the actual number of valid samples on the last physical hop.
"""
import argparse
import json
from pathlib import Path

import torch

from . import feasible_rhythm as net, feasible_rhythm_training as training
from .peer_readout_training import read, sha

OPTIONS = net.ARMS
NAMES = ("low_sources", "controls", "ready")


def inputs(step):
    return (torch.zeros(1, 2, 128), torch.zeros(1, 4, 2, 128),
            torch.zeros(1, 1, sum(net.MEMORY)), *step.initial())


def graph(model, destination, metadata, *, smooth=False):
    """Use an unused output path. Do not package weights with the source distribution."""
    import onnx
    path = Path(destination)
    if path.exists() or path.is_symlink() or path.suffix != ".onnx":
        raise ValueError("Expected a new ONNX file")
    if model.training or any(v.requires_grad or not torch.isfinite(v).all() for v in model.parameters()):
        raise ValueError("Export requires frozen finite weights")
    step = net.Step(model).eval().requires_grad_(False)
    samples = inputs(step)
    input_names = ["physical_mix", "specialists", "global_memory", *NAMES]
    outputs = ["proposed_changes", *("next_"+s for s in NAMES)]
    import io
    buffer = io.BytesIO()
    with torch.no_grad():
        torch.onnx.export(step, samples, buffer, input_names=input_names, output_names=outputs,
                          opset_version=17, dynamo=False, do_constant_folding=True)
    record = onnx.load_model_from_string(buffer.getvalue())
    onnx.checker.check_model(record)
    if [v.name for v in record.graph.input] != input_names or [v.name for v in record.graph.output] != outputs:
        raise ValueError("Changed state or data contract")
    host = "agreed_rhythm" if smooth else "feasible_rhythm"
    schema = "agreed-rhythm-proposal-v1" if smooth else "feasible-rhythm-proposal-v1"
    spec = model.specification()
    if smooth:
        spec["required_host_step"] = "stemgenrt.agreed_rhythm.finish_hop"
    info = dict(schema=schema, states=list(NAMES), hop=128, additional_frames=0,
                input_shapes=[list(x.shape) for x in samples], memory_widths=list(net.MEMORY),
                alignment="after independent priming", output="two stereo proposals, never for direct playback",
                required_host=f"stemgenrt.{host}.finish_hop", specification=spec, source=metadata)
    prop = record.metadata_props.add()
    prop.key, prop.value = "stemgenrt.rhythm", json.dumps(info, sort_keys=True)
    with path.open("xb") as stream:
        stream.write(record.SerializeToString())
    return sha(path)


def export(plan, digest, records, arm, destination):
    p = read(plan)
    training.check_plan(p, plan, digest)
    if arm not in OPTIONS:
        raise ValueError("Unknown guide arm")
    heads = training.deploy(p, digest, records, "cpu")
    info = dict(plan_sha256=digest, endpoint_sha256=sha(records/"endpoint.json"),
                checkpoint_sha256=sha(records/"current.pt"), arm=arm,
                parents={k:v["sha256"] for k,v in p["models"].items()})
    return graph(heads[arm], destination, info)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--arm", choices=OPTIONS, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    print(export(args.plan, args.sha256, args.records, args.arm, args.output))
