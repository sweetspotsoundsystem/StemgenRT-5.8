"""One embedded stereo graph or three workers which read preceding GRU states.

All workers read the same 128-sample block. Borrowed inputs are read-only
views into the first layer of a peer's previous local state. Bind them
before dispatch and never reference any peer's newly written state.
"""
import io
import json
from pathlib import Path

import torch
from torch import nn

from . import latent_exchange as task, specialist_exchange_export as base
from . import band_state_remix_export as transfer
from ._export.helpers import model_state_sha256,sha

SLOTS = (0,5,9,13)
H = task.H


def export_fp32(model,destination):
    """Write the entire one-hop model with no external alignment stage."""
    task.check_inline(model)
    return base.export_adapter(model,destination,model_type=task.StreamingExchange,
             inspect=task.inspect_adapter,render=task.render,schema="inline-"+task.SCHEMA)


def neighbors(index):
    if type(index) is not int or not 0<=index<3:
        raise ValueError("Expected one of the three streaming workers")
    return tuple(i for i in range(3) if i!=index)


def interface(model,index):
    others = neighbors(index)
    full = base.interface(model,task.StreamingExchange)
    left,right = SLOTS[index:index+2]
    own = full["state_names"][left:right]
    shared = ["previous_"+task.SOURCES[i]+"_layer0" for i in others]
    extra = [[1,task.BANDS[i],task.WIDTHS[i]] for i in others]
    shapes = full["input_shapes"][left+1:right+1]
    return dict(input_names=["audio_chunk",*own,*shared],
                output_names=["separated_chunk",*("next_"+name for name in own)],
                input_shapes=[[1,2,H],*shapes,*extra],
                output_shapes=[[1,1,2,H],*shapes],state_names=own,
                peer_state_indices=[task.model.LOCAL[i] for i in others],peer_layer=0)


class Worker(nn.Module):
    """Retain one foreground and its updated state. Trace away unrelated operations."""
    def __init__(self,model,index):
        super().__init__()
        self.others = neighbors(index)
        self.i = index
        self.start,self.stop = SLOTS[index:index+2]
        wrapper = base.Wrapper(model,task.render)
        self.peers = wrapper.peers
        self.bridge = wrapper.adapter.bridge
        self.empty = tuple(torch.zeros_like(t,device="cpu") for t in model.initial_state(1)[:13])

    def forward(self,audio_chunk,*inputs):
        states = list(self.empty)
        states[self.start:self.stop] = inputs[:-2]
        # Bass has the same short history at the end of its long history.
        # The carrier is computed from this worker's own copy of the stream.
        states[0] = states[self.start][...,-896:]
        for j,first in zip(self.others,inputs[-2:],strict=True):
            # The second slice is unreachable from the selected output.
            states[task.model.LOCAL[j]] = first.expand(2,-1,-1)
        bands,spectrum,wave,after = task.stream.analyze(
            self.peers,audio_chunk,states,export=True,exchange=self.bridge)
        child = self.peers[task.SOURCES[self.i]]
        mask = child.backbone.decode_masks(bands[self.i])
        signal,tail = task.stream.synthesis_frame(
            child,mask,spectrum,states[self.start+3],export=True)
        if self.i==0:
            signal = signal+wave
        result = list(after[self.start:self.stop])
        result[3] = tail
        return signal[:,None],*result


def _write(model,index,destination,identity):
    import onnx
    layout = interface(model,index)
    source = task.SOURCES[index]
    inputs = tuple(torch.zeros(shape,dtype=torch.float32) for shape in layout["input_shapes"])
    buffer = io.BytesIO()
    torch.onnx.export(Worker(model,index).eval(),inputs,buffer,input_names=layout["input_names"],
                      output_names=layout["output_names"],opset_version=17,
                      do_constant_folding=True,dynamo=False)
    graph = onnx.load_model_from_string(buffer.getvalue())
    for side in ("input","output"):
        items = list(getattr(graph.graph,side))
        if ([item.name for item in items]!=layout[side+"_names"] or
                [[dim.dim_value for dim in item.type.tensor_type.shape.dim] for item in items]!=layout[side+"_shapes"]
                or any(item.type.tensor_type.elem_type!=onnx.TensorProto.FLOAT for item in items)):
            raise ArithmeticError("Invalid branch interface")
    meta = dict(schema=task.SCHEMA+"-worker",source=source,arm=model.adapter.arm,
                interface=layout,model_sha256=identity,native_host_qualified=False)
    onnx.helper.set_model_props(graph,{"stemgenrt.experimental":json.dumps(meta,sort_keys=True)})
    onnx.checker.check_model(graph,full_check=True)
    path = destination/(source+".onnx")
    with path.open("xb") as f:
        f.write(graph.SerializeToString())
    return meta|dict(path=path.name,sha256=sha(path),bytes=path.stat().st_size)


@torch.no_grad()
def export_workers(model,destination):
    """Export the three branches and their exact, jointly trained native readout."""
    base.interface(model,task.StreamingExchange)
    live = task.inspect_adapter(model.adapter,model.adapter.arm)
    task.check_inline(model)
    root = Path(destination)
    if root.exists() or root.is_symlink():
        raise ValueError("Choose a new deployment directory")
    digest = model_state_sha256(model)
    devices = sorted({t.device.index for t in model.parameters() if t.is_cuda})
    root.mkdir(parents=True)
    with torch.random.fork_rng(devices=devices):
        parts = [_write(model,i,root,digest) for i in range(3)]
        # Only the output filter is encoded by the existing native format.
        # The branch graphs above contain both the workers and the bridge.
        previous = task.model.StreamingRemix(dict(model.peers.items()),model.adapter.head)
        final = transfer.export_native(previous,root/"worker.bin")
    if model_state_sha256(model)!=digest:
        raise ArithmeticError("Worker export changed the live weights")
    result = dict(schema=task.SCHEMA+"-split",architecture=live,model_sha256=digest,branches=parts,
             transfer=final,transfer_path="worker.bin",peer_input_bank="previous",native_host_qualified=False)
    with (root/"manifest.json").open("x") as f:
        json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)
    return result
