"""Fixed-hop FP32 ONNX export of the frozen specialists and the learned exchange."""
from pathlib import Path
import copy
import json

import torch
from torch import nn

from . import specialist_exchange as link, specialist_exchange_stream as stream
from . import band_export, specialist_export
from ._export.helpers import model_state_sha256, sha


def interface(model,model_type=stream.StreamingExchange):
    if type(model) is not model_type or any(x.training for x in model.modules()):
        raise ValueError("Expected an evaluation-mode exchange model")
    stream.verify(model.peers)
    names = [k+"_"+s for k in link.SOURCES for s in model.peers[k].state_names]
    if hasattr(model,"additional_states"):
        names.extend(model.additional_states)
    elif model.adapter.arm=="previous":
        names.append("pending_messages")
    states = model.initial_state(1)
    if len(names)!=len(states) or len(set(names))!=len(names):
        raise ValueError("Ambiguous stream states")
    shapes = [list(x.shape) for x in states]
    return dict(state_names=names,input_names=["audio_chunk",*names],
                output_names=["separated_chunk",*("next_"+s for s in names)],
                input_shapes=[[1,2,128],*shapes],output_shapes=[[1,4,2,128],*shapes])


class Wrapper(nn.Module):
    def __init__(self,model,render=stream.render):
        super().__init__()
        self.render = render
        self.peers = nn.ModuleDict()
        for k in link.SOURCES:
            exporter = band_export if k=="vocals" else specialist_export
            self.peers[k] = exporter.make_export_copy(model.peers[k]).model
        self.adapter = copy.deepcopy(model.adapter).cpu().eval().requires_grad_(False)

    def forward(self, audio_chunk, *states):
        outputs,updated = self.render(self.peers,self.adapter,audio_chunk,states,export=True)
        return outputs,*updated


def export_fp32(model,destination):
    """Write a separate experimental graph. Do not overwrite production assets."""
    return export_adapter(model,destination,model_type=stream.StreamingExchange,
                          inspect=link.inspect_adapter,render=stream.render,
                          schema="experimental-specialist-exchange-fp32-v1")


def export_adapter(model,destination,*,model_type,inspect,render,schema):
    """Verify the selected model family and check the complete one-hop interface."""
    import onnx
    path = Path(destination)
    if path.exists() or path.is_symlink():
        raise ValueError("Expected a new graph destination")
    contract = interface(model,model_type)
    info = inspect(model.adapter,model.adapter.arm)
    before = model_state_sha256(model)
    devices = sorted({v.device.index for v in model.parameters() if v.is_cuda})
    with torch.random.fork_rng(devices=devices),torch.no_grad():
        wrapper = Wrapper(model,render).eval()
        fake = tuple(torch.zeros(x,dtype=torch.float32) for x in contract["input_shapes"])
        import io
        target = io.BytesIO()
        torch.onnx.export(wrapper,fake,target,input_names=contract["input_names"],
                          output_names=contract["output_names"],opset_version=17,
                          do_constant_folding=True,dynamo=False)
        graph = onnx.load_model_from_string(target.getvalue())
    if model_state_sha256(model)!=before:
        raise ArithmeticError("Export mutated model parameters")
    meta = dict(schema=schema,model_sha256=before,
                interface=contract,architecture=info,native_host_qualified=False)
    onnx.helper.set_model_props(graph,{"stemgenrt.experimental":json.dumps(meta,sort_keys=True)})
    onnx.checker.check_model(graph,full_check=True)
    for side in ("input","output"):
        entries = list(getattr(graph.graph,side))
        shapes = [[z.dim_value for z in x.type.tensor_type.shape.dim] for x in entries]
        if ([x.name for x in entries]!=contract[side+"_names"] or shapes!=contract[side+"_shapes"]
                or any(x.type.tensor_type.elem_type!=onnx.TensorProto.FLOAT for x in entries)):
            raise ArithmeticError("Export changed the fixed streaming interface")
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("xb") as f:
        f.write(graph.SerializeToString())
    return dict(**meta,onnx_sha256=sha(path),bytes=path.stat().st_size)


def load_fitted(p,folder,h,arm):
    """Recreate the selected final model for inference. No optimizer or data loading."""
    from . import checkpoint, specialist_exchange_training as train
    if (arm not in link.ARMS or p["schema"]!=link.SCHEMA or p["parent_hashes"]!=train.data.RELEASE
            or p["training"]!=train.TRAINING or p["objective"]["primary"]!="current"):
        raise ValueError("Unknown model or mismatched method")
    peers = {k:checkpoint.load_model(p["models"][k]["path"],expected_sha256=p["models"][k]["sha256"],
                role="ema",device="cpu") for k in link.SOURCES}
    train.data.verify_parents(peers)
    return stream.StreamingExchange(peers,train.load_adapters(folder,h,"cpu")[arm])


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
