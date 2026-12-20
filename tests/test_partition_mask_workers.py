"""Independent stage boundaries, byte parity, and rejection of unsupported parent graphs."""
import json

import pytest
import torch

from stemgenrt import contextual_masks, contextual_masks_export, coherent_masks, coherent_masks_export
from stemgenrt import coded_masks, coded_masks_export
from stemgenrt import fader_masks, fader_masks_export
from stemgenrt import matrix_masks, matrix_masks_export
from stemgenrt import mask_competition, mask_competition_export
from stemgenrt import partition_mask_workers as p
from stemgenrt.banded import BandSeparator
from stemgenrt.specialist import SpecialistSeparator


def source(folder,context,arm="joint"):
    with torch.random.fork_rng(devices=[]),torch.no_grad():
        torch.manual_seed(505)
        peers = {k:SpecialistSeparator(source=k).eval() for k in ("drums","bass")}
        peers["vocals"] = BandSeparator().eval()
        for net in peers.values():
            net.requires_grad_(False)
        if context=="faders":
            head = fader_masks.FaderMasks
            model = fader_masks.StreamingFaders
            export = fader_masks_export
        elif context=="matrix":
            head = matrix_masks.MatrixMasks
            model = matrix_masks.StreamingMatrix
            export = matrix_masks_export
        elif context=="coded":
            head = coded_masks.CodedMasks
            model = coded_masks.StreamingCoded
            export = coded_masks_export
        elif context=="phase":
            head = coherent_masks.CoherentMasks
            model = coherent_masks.StreamingCoherent
            export = coherent_masks_export
        elif context:
            head = contextual_masks.ContextMasks
            model = contextual_masks.StreamingContext
            export = contextual_masks_export
        else:
            head = mask_competition.Competition
            model = mask_competition.StreamingCompetition
            export = mask_competition_export
        adapter = head(arm)
        for layer in adapter.update:
            layer.weight.normal_(std=.075)
        file = folder/"parent.onnx"
        info = export.export_fp32(model(peers,adapter),file)
    return file,info["onnx_sha256"]


@pytest.mark.parametrize("context",[False,True,"phase","coded","matrix","faders"])
def test_joint_workers(context,tmp_path):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    file,digest = source(tmp_path,context)
    dest = tmp_path/"stages"
    with pytest.raises(ValueError,match="SHA-256"):
        p.partition(file,dest,"0"*64)
    assert not dest.exists()
    manifest = p.partition(file,dest,digest)
    assert manifest==json.loads((dest/"manifest.json").read_bytes())
    assert manifest["parent_sha256"]==p.digest(file.read_bytes())==digest
    assert manifest["stages"]==[[0,1,2],[3,4,5],[6]]
    assert manifest["weights_and_training_unchanged"] and not manifest["native_host_qualified"]
    checks = manifest["preflight"]
    assert checks["equal_bytes"] and checks["includes_reset"] and checks["includes_restore"]
    assert checks["calls"]==16 and checks["states"]==13
    original = onnx.load(file)
    nodes = {n.SerializeToString() for n in original.graph.node}
    tensors = {n.SerializeToString() for n in original.graph.initializer}
    used,seen,transforms = set(),set(),[]
    available = set(p.INPUTS)
    for stage in manifest["stages"]:
        results = set()
        for i in stage:
            row = manifest["tasks"][i]
            child = dest/row["file"]
            assert p.digest(child.read_bytes())==row["sha256"] and child.stat().st_size==row["bytes"]
            graph = onnx.load(child).graph
            assert [w.name for w in graph.input]==row["inputs"] and set(row["inputs"])<=available
            assert [w.name for w in graph.output]==row["outputs"]
            assert not set(row["outputs"])&(available|results)
            results.update(row["outputs"])
            transforms.append(sum(n.op_type=="DFT" for n in graph.node))
            used.update(n.SerializeToString() for n in graph.node)
            seen.update(n.SerializeToString() for n in graph.initializer)
        available.update(results)
    assert transforms==[1,2,1,1,1,1,0]
    assert used==nodes and seen==tensors and set(p.OUTPUTS)<=available
    with pytest.raises(FileExistsError):
        p.partition(file,dest,digest)

    # Reject a residual that silently exchanges the ordering of Bass and Drums.
    lookup = {x:n for n in original.graph.node for x in n.output}
    masks = lookup["separated_chunk"].input
    subtract = lookup[lookup[masks[3]].input[0]]
    both = lookup[lookup[subtract.input[1]].input[0]]
    both.input[0],both.input[1] = both.input[1],both.input[0]
    with pytest.raises(ValueError,match="summation order"):
        p.layout(original)


def test_refuse_a_local_mask_without_messages(tmp_path):
    pytest.importorskip("onnx")
    file,digest = source(tmp_path,True,"local")
    with pytest.raises(ValueError,match="joint"):
        p.partition(file,tmp_path/"sub",digest)
    assert not (tmp_path/"sub").exists()


@pytest.mark.parametrize("size",[-1,0])
def test_no_symbolic_boundary(size):
    onnx = pytest.importorskip("onnx")
    t = onnx.helper.make_tensor_value_info("unknown",onnx.TensorProto.FLOAT,[1,size,128])
    with pytest.raises(ValueError,match="static"):
        p.shape(t)
