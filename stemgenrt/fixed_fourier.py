"""Export the three release workers with fixed, CPU-only FP32 Fourier transforms.

Use with fixed_fourier.h and ONNX Runtime 1.26.0. Each worker retains its
original interface, inference schedule and trained parameters. This optional
native path requires explicit operator registration and target-host checks.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import onnx
from onnx import helper
import onnxruntime as ort

from .partition_independent import partition_model

PARENT = "0a49388dd2a47986ab9a161c8764c22853b4d601c188ac052eb530f076d513c7"
DOMAIN = "local.stemgenrt.inline"
FORMS = {"Analysis1024": (1024, False), "Analysis4096": (4096, False),
         "Synthesis1024": (1024, True)}
WORKERS = {"drums": 5, "bass": 4, "vocals": 4}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def reference(n, inverse, half):
    """Construct a single transform with the exact opset used by the parent."""
    if (n, inverse) not in FORMS.values() or (inverse and half):
        raise ValueError("Unsupported stereo transform")
    def spec(key, length, width):
        return helper.make_tensor_value_info(key, onnx.TensorProto.FLOAT, [2, length, width])
    length = helper.make_tensor("length", onnx.TensorProto.INT64, [], [n])
    op = helper.make_node("DFT", ["x", "length"], ["z"], axis=1,
                          inverse=int(inverse), onesided=int(half))
    graph = helper.make_graph([op], "reference", [spec("x", n, 2 if inverse else 1)],
                              [spec("z", n//2+1 if half else n, 2)], [length])
    return helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)])


def response(n, inverse):
    """Measure the signed phase of every bin, including the second half."""
    if ort.__version__ != "1.26.0":
        raise ValueError("Use the reviewed ONNX Runtime version 1.26.0")
    graph = reference(n, inverse, False)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    runner = ort.InferenceSession(graph.SerializeToString(), opts, providers=["CPUExecutionProvider"])
    x = np.zeros((2, n, 2 if inverse else 1), np.float32)
    x[:, 1, 0] = 1.
    y, = runner.run(["z"], {"x": x})
    # Undo inverse normalization by an exact power of two.
    y *= n if inverse else 1
    target = np.exp((2j if inverse else -2j)*np.pi/n*np.arange(n))
    if (y.dtype != np.float32 or y.shape != (2, n, 2) or y[0].tobytes() != y[1].tobytes()
            or not np.all(np.abs(y[0].view(np.complex64)[:, 0]-target) < 1.e-6)):
        raise ValueError("Unsupported runtime phase table")
    return y[0].copy()


def _convert(graph, stem, tables):
    """Rewrite the known seven transforms only, preserving other serialized weights."""
    if (stem not in WORKERS or [(o.domain, o.version) for o in graph.opset_import] != [("", 17)]
            or set(tables) != set(FORMS)):
        raise ValueError("Unexpected worker, opset or phase tables")
    g = graph.graph
    expected = ["Analysis1024"] + (["Analysis4096"] if stem=="bass" else []) + ["Synthesis1024"]
    nodes = [node for node in g.node if node.op_type=="DFT"]
    if len(nodes) != len(expected):
        raise ValueError("Unexpected transform count")
    constants = {v.name:v for v in g.initializer}
    constants.update({v.output[0]:helper.get_attribute_value(v.attribute[0])
                      for v in g.node if v.op_type=="Constant" and v.attribute[0].name=="value"})
    shapes = {v.name:v for v in (*g.value_info, *g.output)}
    for index, (node, key) in enumerate(zip(nodes, expected, strict=True)):
        n, inverse = FORMS[key]
        name = f"/{stem}/DFT"+(f"_{index}" if index else "")
        attrs = {a.name:helper.get_attribute_value(a) for a in node.attribute}
        if (node.domain or node.name != name or len(node.input) != 2 or len(node.output) != 1
                or attrs != dict(axis=1, inverse=int(inverse), onesided=int(not inverse))
                or node.input[1] not in constants):
            raise ValueError("Unexpected transform signature")
        length = onnx.numpy_helper.to_array(constants[node.input[1]])
        if length.dtype != np.int64 or length.shape != () or int(length) != n:
            raise ValueError("Unexpected transform length")
        values = tables[key]
        if (values.dtype != np.float32 or values.shape != (n, 2)
                or not np.isfinite(values).all()):
            raise ValueError("Invalid phase table")
        out = node.output[0]
        shape = [2, n if inverse else n//2+1, 2]
        if out in shapes:
            tensor = shapes[out].type.tensor_type
            if tensor.elem_type != onnx.TensorProto.FLOAT or [t.dim_value for t in tensor.shape.dim] != shape:
                raise ValueError("Unexpected transform output")
        else:
            g.value_info.append(helper.make_tensor_value_info(out, onnx.TensorProto.FLOAT, shape))
        node.CopyFrom(helper.make_node(key, [node.input[0]], [out], domain=DOMAIN, name=node.name,
                                       roots=values.ravel().tolist()))
    graph.opset_import.append(helper.make_opsetid(DOMAIN, 1))
    onnx.checker.check_model(graph)
    return expected


def export_workers(source, destination):
    """Write new native-only worker graphs. Leave the parent and existing exports intact."""
    source, destination = Path(source), Path(destination)
    if destination.exists() or destination.is_symlink():
        raise ValueError("Choose a new output directory")
    raw = source.read_bytes()
    if digest(raw) != PARENT:
        raise ValueError("Expected the original independent FP32 model")
    tables = {key:response(*form) for key, form in FORMS.items()}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
        temp = Path(folder)
        origin = temp/"parent.onnx"
        origin.write_bytes(raw)
        details = partition_model(origin, temp/"original")
        parts = details["branches"]
        if details["parent_sha256"] != PARENT or len(parts) != len(WORKERS):
            raise ValueError("Unexpected independent model split")
        prepared = {}
        records = []
        for (stem, count), branch in zip(WORKERS.items(), parts, strict=True):
            name = stem+".onnx"
            model = (temp/"original"/name).read_bytes()
            if (branch["path"] != name or branch["state_count"] != count
                    or digest(model) != branch["sha256"]):
                raise ValueError("Unexpected worker identity")
            child = onnx.load_model_from_string(model)
            forms = _convert(child, stem, tables)
            prepared[name] = child.SerializeToString()
            records.append(dict(path=name, state_count=count, transforms=forms,
                                original_sha256=digest(model), sha256=digest(prepared[name])))
    manifest = dict(schema="fixed-worker-transforms-v1", parent_sha256=PARENT, runtime=ort.__version__,
                    implementation_sha256=digest(Path(__file__).with_suffix(".h").read_bytes()),
                    domain=DOMAIN, phase_sha256={key:digest(t.tobytes()) for key,t in tables.items()},
                    branches=records, sample_rate=44100, hop_samples=128, added_delay_samples=0,
                    additional_states=0, training_weights_changed=False, deployment_qualified=False)
    destination.mkdir()
    for name, blob in prepared.items():
        with (destination/name).open("xb") as f:
            f.write(blob)
    with (destination/"manifest.json").open("x", encoding="utf8") as f:
        f.write(json.dumps(manifest, indent=2)+"\n")
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True)
    p.add_argument("--destination", required=True)
    args = p.parse_args()
    print(json.dumps(export_workers(args.source, args.destination), indent=2))


if __name__ == "__main__":
    main()
