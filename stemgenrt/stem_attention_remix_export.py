"""Export one live block per call with built-in inline alignment, or native worker weights."""
import json
from pathlib import Path

import torch

from . import stem_attention_remix as link
from .hop_remix_export import check_inline, emit_inline
from .specialist_exchange_export import export_adapter
from ._export.helpers import sha


def export_fp32(model,destination):
    if type(model) is not link.StreamingRemix or model.training:
        raise ValueError("Expected an evaluation-mode live stem attention model")
    check_inline(model)

    def render(peers,adapter,audio,states,*,export=False):
        raw,after = link.render(peers,adapter,audio,states,export=export)
        return emit_inline(raw,audio,after),after

    return export_adapter(model,destination,model_type=link.StreamingRemix,
                          inspect=link.inspect_adapter,render=render,schema="inline-"+link.SCHEMA)


def _export_reference(model,destination):
    """Raw synthesis alignment for comparison with the historical waveform tests."""
    def reference(adapter,arm):
        return link.inspect_adapter(adapter,arm)|dict(graph_alignment_samples=128,
                   algorithmic_latency_samples=256,reference_only=True,embedded_inline_output=False,
                   discard_initial_samples=128,inline_function="emit_inline",host_postprocessing=True)
    return export_adapter(model,destination,model_type=link.StreamingRemix,
                          inspect=reference,render=link.render,
                          schema="experimental-stem-attention-remix-fp32-v1")


def load_fitted(p,folder,h,arm):
    """Recreate the selected final model for inference. No optimizer or data loading."""
    from . import checkpoint, stem_attention_remix_training as train
    if "visits" in p:
        from . import visit_remix_training as refreshed
        if refreshed.reference is not train:
            raise ValueError("Different live model in visit schedule")
        refreshed.verify_recipe(p)
        train = refreshed
    if (arm not in link.ARMS or p["schema"]!=link.SCHEMA or p["parent_hashes"]!=train.data.RELEASE
            or p["training"]!=train.TRAINING or p["objective"]["primary"]!="joint"):
        raise ValueError("Unknown model or mismatched method")
    peers = {k:checkpoint.load_model(p["models"][k]["path"],expected_sha256=p["models"][k]["sha256"],
                role="ema",device="cpu") for k in link.SOURCES}
    train.data.verify_parents(peers)
    return link.StreamingRemix(peers,train.load_adapters(folder,h,"cpu")[arm])


TAG = b"SGRT-STEM-ATTENTION-1\n"
COUNT = 31384+512+32*3+2*128+1


def native_bytes(model):
    """Export the small final stage that reads the original workers' output and tail states."""
    import hashlib
    from ._export.helpers import model_state_sha256
    if type(model) is not link.StreamingRemix or model.training:
        raise ValueError("Expected an evaluation-mode live model")
    link.stream.verify(model.peers)
    net = model.adapter
    spec = link.inspect_adapter(net,net.arm)
    if (spec["parameters"]!=31384 or spec["additional_state_floats"]!=6656
            or spec["algorithmic_latency_samples"]!=255 or spec["graph_alignment_samples"]!=127 or spec["lookahead_added_samples"]!=0
            or spec["inline_delay_samples"]!=255 or spec["added_dense_macs_per_hop"]!=486400
            or spec["offsets"]!=list(range(-6,1))):
        raise ValueError("The live model and native layout differ")
    before = model_state_sha256(net)
    divisor = model.peers[link.SOURCES[0]].synthesis.spectral_denominator
    if (divisor.shape!=(link.H,) or not (divisor>0.).all()):
        raise ValueError("Invalid spectral normalization")
    values = [v for layer in (*net.projection,*net.layers) for v in (layer.weight.t(),layer.bias)]
    values.extend([net.window,net.coordinates,net.edges,divisor,
                   net.window.new_tensor([link.ARMS.index(net.arm)])])
    if any(t.dtype!=torch.float32 or not torch.isfinite(t).all() for t in values):
        raise ValueError("Expected finite FP32 coefficients")
    blob = TAG+b"".join(t.detach().cpu().numpy().astype("<f4",copy=False).tobytes(order="C")
                        for t in values)
    if len(blob)!=len(TAG)+4*COUNT or before!=model_state_sha256(net):
        raise ValueError("The live transfer changed during export")
    meta = dict(schema="live-stem-attention-transfer-v1",arm=net.arm,adapter_sha256=before,
                sha256=hashlib.sha256(blob).hexdigest(),bytes=len(blob),architecture=spec,
                workers={k:model_state_sha256(model.peers[k]) for k in link.SOURCES},
                states=list(model.additional_states),shapes=[list(s) for s in link.SHAPES],
                numerator_tail_indices=[3,8,12],last_global_indices=list(link.GLOBAL),
                last_global_widths=list(link.WIDTHS),previous_and_current=True,native_host_qualified=False,
                inline=check_inline(model)|dict(required_function="process_inline"))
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
