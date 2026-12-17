"""Numerical and structural checks for the optional stereo worker transforms."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
from stemgenrt import fixed_fourier as fft


@pytest.fixture(scope="module")
def tables():
    return {key:fft.response(*form) for key,form in fft.FORMS.items()}


@pytest.fixture(scope="module")
def native(tmp_path_factory):
    compiler = shutil.which("c++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("A C++17 compiler is required")
    root = tmp_path_factory.mktemp("native-transform")
    source = root/"probe.cpp"
    source.write_text(r"""
#define STEMGENRT_FOURIER_STANDALONE
#include "fixed_fourier.h"
#include <iostream>
#include <string>

template<int N, bool Inverse> void probe(){
    using T = stemgenrt::fourier::Kernel<N,Inverse>;
    std::vector<float> table(2*N), input(2*N*T::parts), output(4*T::bins);
    std::cin.read(reinterpret_cast<char*>(table.data()),sizeof(float)*table.size());
    if(!std::cin)throw std::runtime_error("Short phase table");
    const T transform(table);
    while(std::cin.peek()!=EOF){
        std::cin.read(reinterpret_cast<char*>(input.data()),sizeof(float)*input.size());
        if(!std::cin)throw std::runtime_error("Short signal");
        transform.process(input.data(),output.data());
        std::cout.write(reinterpret_cast<const char*>(output.data()),sizeof(float)*output.size());
    }
}

int main(int argc,char** argv){
    if(argc!=2)return 1;
    try{
        const std::string mode=argv[1];
        if(mode=="Analysis1024")probe<1024,false>();
        else if(mode=="Analysis4096")probe<4096,false>();
        else if(mode=="Synthesis1024")probe<1024,true>();
        else return 2;
    }catch(const std::exception&){
        return 3;
    }
    return 0;
}
""")
    exe = root/"probe"
    subprocess.run([compiler, "-std=c++17", "-O3", "-ffp-contract=off", "-Wall", "-Wextra",
                    "-Werror", "-I", str(Path(fft.__file__).parent), source, "-o", exe],
                   env={**os.environ, "TMPDIR":str(root)}, check=True)
    return exe


@pytest.mark.parametrize("key", fft.FORMS)
def test_stereo_matches_runtime(native, tables, key):
    n, inverse = fft.FORMS[key]
    reference = fft.reference(n, inverse, not inverse)
    opts = ort.SessionOptions()
    opts.inter_op_num_threads = opts.intra_op_num_threads = 1
    runner = ort.InferenceSession(reference.SerializeToString(), opts, providers=["CPUExecutionProvider"])
    x = np.random.default_rng(81).standard_normal((24, 2, n, 2 if inverse else 1)).astype("f")
    x[:7] = 0.
    for i, j in enumerate((0, 1, 127, 128, n-1), 1):
        x[i, 0, j, 0] = 1.
        x[i, 1, n-j-1, -1] = -1.
    x[6, 1] = -0.
    x[7] *= 1.e-12
    x[8] *= 100.
    x[9] = np.where(np.arange(n).reshape(n, 1)%2, -1., 1.)
    expected = np.stack([runner.run(["z"], {"x":row})[0] for row in x])
    trial = subprocess.run([native, key], input=tables[key].tobytes()+x.tobytes(),
                           stdout=subprocess.PIPE, check=True)
    assert trial.stdout == expected.tobytes()


@pytest.mark.parametrize("value", (np.nan, np.inf, -1., 2.))
@pytest.mark.parametrize("key", fft.FORMS)
def test_native_rejects_changed_phases(native, tables, key, value):
    phase = tables[key].copy()
    phase[0, 0] = value
    assert subprocess.run([native, key], input=phase.tobytes()).returncode == 3


@pytest.mark.parametrize("n,inverse,half", [(0,False,False), (512,True,False),
                                           (1024,True,True), (4096,True,False)])
def test_form(n, inverse, half):
    with pytest.raises(ValueError):
        fft.reference(n, inverse, half)


def worker(stem):
    keys = ["Analysis1024", "Synthesis1024"]
    if stem=="bass":
        keys.insert(1, "Analysis4096")
    nodes, inputs, outputs, arrays = [], [], [], []
    for i,key in enumerate(keys):
        n, inverse = fft.FORMS[key]
        g = fft.reference(n, inverse, not inverse).graph
        node = g.node[0]
        node.name = f"/{stem}/DFT"+(f"_{i}" if i else "")
        node.input[0] = g.input[0].name = f"x{i}"
        node.input[1] = g.initializer[0].name = f"length{i}"
        node.output[0] = g.output[0].name = f"y{i}"
        nodes.append(node)
        inputs.append(g.input[0])
        arrays.append(g.initializer[0])
        outputs.append(g.output[0])
    nodes.append(onnx.helper.make_node("Identity", ["y0"], ["other"]))
    graph = onnx.helper.make_graph(nodes, "fixtures", inputs, outputs, arrays)
    return onnx.helper.make_model(graph, ir_version=8, opset_imports=[onnx.helper.make_opsetid("",17)])


@pytest.mark.parametrize("stem", fft.WORKERS)
def test_no_other_graph_changes(stem, tables):
    model = worker(stem)
    def preserved(g):
        return [x.SerializeToString() for x in [*g.input, *g.output, *g.initializer, g.node[-1]]]
    before = preserved(model.graph)
    kinds = fft._convert(model, stem, tables)
    assert preserved(model.graph) == before
    assert len(kinds) == (3 if stem=="bass" else 2)
    for node,key in zip(model.graph.node[:-1], kinds, strict=True):
        assert (node.domain, node.op_type) == (fft.DOMAIN, key)
        assert len(node.input) == 1
        actual = np.array(onnx.helper.get_attribute_value(node.attribute[0]), "f")
        assert actual.tobytes() == tables[key].tobytes()
    with pytest.raises(ValueError):
        fft._convert(model, stem, tables)


@pytest.mark.parametrize("bad", ["name", "axis", "length", "shape", "size", "missing", "domain", "count"])
def test_changed_worker(bad, tables):
    model = worker("bass")
    graph = model.graph
    if bad=="name":
        graph.node[0].name = "missing"
    if bad=="axis":
        next(a for a in graph.node[0].attribute if a.name=="axis").i = 2
    if bad=="length":
        graph.initializer[1].int64_data[0] = 1024
    if bad=="shape":
        graph.output[2].type.tensor_type.shape.dim[1].dim_value = 2048
    if bad=="size":
        tables = tables|{"Analysis1024":tables["Analysis1024"][:-1]}
    if bad=="missing":
        tables = {}
    if bad=="domain":
        graph.node[2].domain = "unknown"
    if bad=="count":
        del graph.node[1]
    with pytest.raises(ValueError):
        fft._convert(model, "bass", tables)


def test_reject_other_bytes_and_preserve_existing(tmp_path):
    source = tmp_path/"source.onnx"
    source.write_bytes(b"incorrect")
    target = tmp_path/"workers"
    with pytest.raises(ValueError, match="original"):
        fft.export_workers(source, target)
    assert not target.exists()
    target.mkdir()
    keep = target/"manifest.json"
    keep.write_bytes(b"keep")
    with pytest.raises(ValueError, match="new output"):
        fft.export_workers(source, target)
    assert keep.read_bytes() == b"keep"


def test_export_receipt(tmp_path, monkeypatch):
    source = tmp_path/"parent"
    source.write_bytes(b"synthetic graph")
    identity = hashlib.sha256(source.read_bytes()).hexdigest()
    monkeypatch.setattr(fft, "PARENT", identity)
    def split(raw, dest):
        assert raw.read_bytes()==source.read_bytes()
        dest.mkdir()
        details = []
        for name,count in fft.WORKERS.items():
            path = dest/(name+".onnx")
            onnx.save(worker(name), path)
            details.append(dict(path=path.name, state_count=count,
                                sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        return dict(parent_sha256=identity, branches=details)
    monkeypatch.setattr(fft, "partition_model", split)
    target = tmp_path/"workers"
    data = fft.export_workers(source, target)
    assert set(tmp_path.iterdir())=={source,target}
    assert data==json.loads((target/"manifest.json").read_bytes())
    assert not data["deployment_qualified"] and not data["training_weights_changed"]
    assert data["added_delay_samples"]==data["additional_states"]==0
    assert (data["hop_samples"],data["sample_rate"])==(128,44100)
    assert sum(row["state_count"] for row in data["branches"])==13
    for item in data["branches"]:
        assert hashlib.sha256((target/item["path"]).read_bytes()).hexdigest()==item["sha256"]
        assert item["original_sha256"]!=item["sha256"]
