"""Experimental FP32 export of the causal 128-sample hop model."""
import json
from pathlib import Path

import torch

from . import hop_remix as link
from .specialist_exchange_export import export_adapter
from ._export.helpers import sha


class Spectrum(torch.autograd.Function):
    @staticmethod
    def forward(ctx,audio):
        return torch.view_as_real(torch.fft.rfft(audio,n=512,dim=-1))

    @staticmethod
    def symbolic(g,audio):
        axis = g.op("Constant",value_t=torch.tensor([-1],dtype=torch.int64))
        length = g.op("Constant",value_t=torch.tensor(512,dtype=torch.int64))
        result = g.op("DFT",g.op("Unsqueeze",audio,axis),length,axis_i=1,inverse_i=0,onesided_i=1)
        return result.setType(audio.type().with_sizes([audio.type().sizes()[0],257,2]))


class Waveform(torch.autograd.Function):
    @staticmethod
    def forward(ctx,pairs):
        return torch.fft.irfft(torch.view_as_complex(pairs.contiguous()),n=512,dim=-1)

    @staticmethod
    def symbolic(g,pairs):
        def constant(t):
            return g.op("Constant",value_t=t)
        b = pairs.type().sizes()[0]
        # DC is real, the Nyquist correction is zero and the upper half is conjugated.
        mask = torch.ones((1,256,2),dtype=torch.float32)
        mask[0,0,1] = 0.
        positive = g.op("Mul",pairs,constant(mask))
        upper = g.op("Gather",positive,constant(torch.arange(255,0,-1,dtype=torch.int64)),axis_i=1)
        upper = g.op("Mul",upper,constant(torch.tensor([1.,-1.])))
        full = g.op("Concat",positive,constant(torch.zeros((b,1,2))),upper,axis_i=1)
        inv = g.op("DFT",full,constant(torch.tensor(512,dtype=torch.int64)),axis_i=1,inverse_i=1,onesided_i=0)
        real = g.op("Gather",inv,constant(torch.tensor(0,dtype=torch.int64)),axis_i=2)
        return real.setType(pairs.type().with_sizes([b,512]))


def export_fp32(model,destination):
    return export_adapter(model,destination,model_type=link.StreamingRemix,
                          inspect=link.inspect_adapter,render=link.render,
                          schema="experimental-hop-remix-fp32-v1")


def load_fitted(p,folder,h,arm):
    """Recreate the selected final model for inference. No optimizer or data loading."""
    from . import checkpoint, hop_remix_training as train
    if (arm not in link.ARMS or p["schema"]!=link.SCHEMA or p["parent_hashes"]!=train.data.RELEASE
            or p["training"]!=train.TRAINING or p["objective"]["primary"]!="joint"):
        raise ValueError("Unknown model or mismatched method")
    peers = {k:checkpoint.load_model(p["models"][k]["path"],expected_sha256=p["models"][k]["sha256"],
                role="ema",device="cpu") for k in link.SOURCES}
    train.data.verify_parents(peers)
    return link.StreamingRemix(peers,train.load_adapters(folder,h,"cpu")[arm])


TAG = b"SGRT-LIVE-HOP-1\n"
COUNT = 11280+512+32*3+2*128+1


def emit_inline(block,audio,after):
    """Retain samples 1..127, then append the exact next sample from returned states.

    The supported spectral and waveform windows start at zero. The denominator
    at zero is one and the transfer leaves both endpoints unchanged. This is
    a stateless operation on a single call, including on the final zero hop.
    """
    if (audio.ndim!=3 or audio.shape[1:]!=(2,link.H)
            or block.shape!=(audio.size(0),4,2,link.H) or len(after) not in (13,15)
            or any(after[j].shape!=(audio.size(0),1,2,link.H) for j in (3,4,8,12))):
        raise ValueError("Expected one stereo call and the returned worker states")
    drums,wave,bass,vocals = (after[j][:,0,:,:1] for j in (3,4,8,12))
    point = link.stream.combine(audio[...,:1],(drums+wave,bass,vocals))
    return torch.cat((block[...,1:],point),dim=-1)


def check_inline(model):
    for key in link.SOURCES:
        d = model.peers[key].synthesis
        if d.spectral_window[0]!=0 or d.spectral_denominator[0]!=1 or d.window[0]!=0:
            raise ValueError("The first sample needs the next call")
    if model.adapter.edges[0]!=0:
        raise ValueError("The transfer changes the first sample")
    return dict(alignment_samples=127,acquisition_samples=128,signal_delay_samples=255,
                hop_samples=128,sample_rate=44100,extra_buffer_samples=0,flush_hops=1,
                state_indices=[3,4,8,12],required_function="emit_inline")


def native_bytes(model):
    """Export the small final stage that reads the original workers' output and tail states."""
    import hashlib
    from ._export.helpers import model_state_sha256
    if type(model) is not link.StreamingRemix or model.training:
        raise ValueError("Expected an evaluation-mode live model")
    link.stream.verify(model.peers)
    net = model.adapter
    spec = link.inspect_adapter(net,net.arm)
    if (spec["parameters"]!=11280 or spec["additional_state_floats"]!=6656
            or spec["algorithmic_latency_samples"]!=256 or spec["lookahead_added_samples"]!=0
            or spec["offsets"]!=list(range(-6,1))):
        raise ValueError("The live model and native layout differ")
    before = model_state_sha256(net)
    divisor = model.peers[link.SOURCES[0]].synthesis.spectral_denominator
    if (divisor.shape!=(link.H,) or not (divisor>0.).all()):
        raise ValueError("Invalid spectral normalization")
    values = [v for layer in net.layers for v in (layer.weight.t(),layer.bias)]
    values.extend([net.window,net.coordinates,net.edges,divisor,
                   net.window.new_tensor([link.ARMS.index(net.arm)])])
    if any(t.dtype!=torch.float32 or not torch.isfinite(t).all() for t in values):
        raise ValueError("Expected finite FP32 coefficients")
    blob = TAG+b"".join(t.detach().cpu().numpy().astype("<f4",copy=False).tobytes(order="C")
                        for t in values)
    if len(blob)!=len(TAG)+4*COUNT or before!=model_state_sha256(net):
        raise ValueError("The live transfer changed during export")
    meta = dict(schema="live-hop-transfer-v1",arm=net.arm,adapter_sha256=before,
                sha256=hashlib.sha256(blob).hexdigest(),bytes=len(blob),architecture=spec,
                workers={k:model_state_sha256(model.peers[k]) for k in link.SOURCES},
                states=list(model.additional_states),shapes=[list(s) for s in link.SHAPES],
                numerator_tail_indices=[3,8,12],native_host_qualified=False,
                inline=check_inline(model))
    return blob,meta


def export_native(model,destination):
    blob,meta = native_bytes(model)
    path = Path(destination)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("xb") as f:
        f.write(blob)
    if sha(path)!=meta["sha256"]:
        raise OSError("Failed to verify live transfer")
    return meta


def main():
    import argparse
    from .peer_readout_training import read
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plan",required=True,type=Path)
    cli.add_argument("--sha256",required=True)
    cli.add_argument("--endpoint-sha256",required=True)
    cli.add_argument("--arm",choices=link.ARMS,required=True)
    cli.add_argument("--destination",required=True,type=Path)
    cli.add_argument("--native",action="store_true",help="Write the C++ transfer weights for three workers")
    args = cli.parse_args()
    records = args.plan.resolve().parent/"records"
    if sha(args.plan)!=args.sha256 or sha(records/"endpoint.json")!=args.endpoint_sha256:
        raise ValueError("Mismatched plan or training receipt")
    m = load_fitted(read(args.plan),records,args.sha256,args.arm)
    written = (export_native if args.native else export_fp32)(m,args.destination)
    print(json.dumps(written,sort_keys=True))


if __name__=="__main__":
    main()
