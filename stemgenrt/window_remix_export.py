"""Export the separate file-only correction graph. Input estimates must already be aligned."""
import copy
import io
import json
from pathlib import Path

import torch
from torch import nn

from . import window_remix as link
from ._export.helpers import model_state_sha256, sha
from .specialist_exchange_data import RELEASE

SIZES = (1,2,4,8)
SCHEMA = "experimental-window-remix-fp32-v1"


class Spectrum(torch.autograd.Function):
    @staticmethod
    def forward(ctx,audio):
        return torch.view_as_real(torch.fft.rfft(audio,n=2048,dim=-1))

    @staticmethod
    def symbolic(g,audio):
        axis = g.op("Constant",value_t=torch.tensor([-1],dtype=torch.int64))
        length = g.op("Constant",value_t=torch.tensor(2048,dtype=torch.int64))
        result = g.op("DFT",g.op("Unsqueeze",audio,axis),length,axis_i=1,inverse_i=0,onesided_i=1)
        return result.setType(audio.type().with_sizes([audio.type().sizes()[0],1025,2]))


class Waveform(torch.autograd.Function):
    @staticmethod
    def forward(ctx,pairs):
        return torch.fft.irfft(torch.view_as_complex(pairs.contiguous()),n=2048,dim=-1)

    @staticmethod
    def symbolic(g,pairs):
        def constant(t):
            return g.op("Constant",value_t=t)
        b = pairs.type().sizes()[0]
        # DC is real, the Nyquist correction is zero and the upper half is conjugated.
        mask = torch.ones((1,1024,2),dtype=torch.float32)
        mask[0,0,1] = 0.
        positive = g.op("Mul",pairs,constant(mask))
        upper = g.op("Gather",positive,constant(torch.arange(1023,0,-1,dtype=torch.int64)),axis_i=1)
        upper = g.op("Mul",upper,constant(torch.tensor([1.,-1.])))
        full = g.op("Concat",positive,constant(torch.zeros((b,1,2))),upper,axis_i=1)
        inv = g.op("DFT",full,constant(torch.tensor(2048,dtype=torch.int64)),axis_i=1,inverse_i=1,onesided_i=0)
        real = g.op("Gather",inv,constant(torch.tensor(0,dtype=torch.int64)),axis_i=2)
        return real.setType(pairs.type().with_sizes([b,2048]))


class Deck(nn.Module):
    def __init__(self,net):
        super().__init__()
        self.net = copy.deepcopy(net).cpu().eval().requires_grad_(False)

    def forward(self,dry,original,*state):
        y,after = self.net.render(dry,original,state,export=True)
        return y,*(t.reshape(1,*shape) for t,shape in zip(after,link.SHAPES,strict=True))


def interface(count):
    if type(count) is not int or count not in SIZES:
        raise ValueError("Invalid number of windows per group")
    n = count*link.STEP
    shapes = [[1,*s] for s in link.SHAPES]
    return dict(input_names=["aligned_dry","original_stems",*link.STATES],
                output_names=["separated_chunk",*("next_"+s for s in link.STATES)],
                input_shapes=[[1,2,n],[1,4,2,n],*shapes],output_shapes=[[1,4,2,n],*shapes])


def export_bytes(model,count):
    import onnx
    contract = interface(count)
    if type(model) is not link.WindowRemix:
        raise ValueError("Need the file correction module")
    spec = link.inspect_adapter(model,model.arm)
    before = model_state_sha256(model)
    devices = sorted({p.device.index for p in model.parameters() if p.is_cuda})
    with torch.random.fork_rng(devices=devices),torch.no_grad():
        graph = Deck(model).eval()
        fake = tuple(torch.zeros(s,dtype=torch.float32) for s in contract["input_shapes"])
        blob = io.BytesIO()
        torch.onnx.export(graph,fake,blob,input_names=contract["input_names"],
                          output_names=contract["output_names"],opset_version=17,dynamo=False)
        parsed = onnx.load_model_from_string(blob.getvalue())
    if model_state_sha256(model)!=before:
        raise ArithmeticError("Export mutated the source model")
    chunk = link.STEP*count
    first = (link.DELAY//chunk+1)*chunk
    complete = ((link.DELAY+chunk-1)//chunk+1)*chunk
    meta = dict(schema=SCHEMA,model_sha256=before,architecture=spec,rate=link.RATE,windows=count,
                chunk_samples=link.STEP*count,alignment_samples=link.DELAY,flush_samples=link.DELAY,
                original_hop=link.H,required_samples=complete+link.H,interface=contract,
                first_nonempty_samples=first+link.H,first_valid_output_count=first-link.DELAY,
                source_sha256=RELEASE,file_playback=True,native_host_qualified=False)
    onnx.helper.set_model_props(parsed,{"stemgenrt.experimental":json.dumps(meta,sort_keys=True)})
    onnx.checker.check_model(parsed,full_check=True)
    for side in ("input","output"):
        nodes = list(getattr(parsed.graph,side))
        shapes = [[dim.dim_value for dim in v.type.tensor_type.shape.dim] for v in nodes]
        if ([v.name for v in nodes]!=contract[side+"_names"] or shapes!=contract[side+"_shapes"]
                or any(v.type.tensor_type.elem_type!=onnx.TensorProto.FLOAT for v in nodes)):
            raise ArithmeticError("Export changed the file interface")
    return parsed.SerializeToString(),meta


def export_fp32(model,count,destination):
    path = Path(destination)
    if path.exists() or path.is_symlink():
        raise ValueError("Use a new path for the experimental graph")
    data,meta = export_bytes(model,count)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("xb") as out:
        out.write(data)
    return dict(**meta,onnx_sha256=sha(path),bytes=len(data))


def load_fitted(p,folder,h,arm):
    """The released models remain separate and are identified in the metadata."""
    from . import window_remix_training as train
    if (arm not in link.ARMS or p["schema"]!=link.SCHEMA or p["parent_hashes"]!=RELEASE
            or p["training"]!=train.TRAINING or p["objective"]["primary"]!="joint"):
        raise ValueError("Unknown model or mismatched method")
    return train.load_adapters(folder,h,"cpu")[arm]


def main():
    import argparse
    from .peer_readout_training import read
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plan",required=True,type=Path)
    cli.add_argument("--sha256",required=True)
    cli.add_argument("--endpoint-sha256",required=True)
    cli.add_argument("--arm",choices=link.ARMS,required=True)
    cli.add_argument("--windows",required=True,type=int,choices=SIZES)
    cli.add_argument("--destination",required=True,type=Path)
    args = cli.parse_args()
    records = args.plan.resolve().parent/"records"
    if sha(args.plan)!=args.sha256 or sha(records/"endpoint.json")!=args.endpoint_sha256:
        raise ValueError("Mismatched plan or training receipt")
    m = load_fitted(read(args.plan),records,args.sha256,args.arm)
    written = export_fp32(m,args.windows,args.destination)
    print(json.dumps(written,sort_keys=True))


if __name__=="__main__":
    main()
