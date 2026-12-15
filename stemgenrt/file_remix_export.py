"""Export fixed groups of consecutive 128-sample hops for a file deck.

Supply one history per deck. Separation still returns the original one-hop
alignment. A host can precompute the stems while its short callback reads
the live controls. A chunk is not an input buffer for a live audio effect.
"""
import copy
import io
import json
from pathlib import Path

import torch
from torch import nn

from . import adaptive_remix as bank, periodic_remix as periodic, spill_remix as spill, allocation_remix as allocation
from . import specialist_exchange_stream as ss
from . import specialist_exchange_export as one
from ._model.dsp import overlap_frames
from ._export.helpers import replace_rmsnorm_layers, model_state_sha256, sha

SIZES = (1, 2, 4, 8, 16, 32)
HOP = 128
SCHEMA = "experimental-file-remix-fp32-v1"


class Original(nn.Module):
    """The independent three-specialist model, with the original 13 states."""
    additional_states = ()

    def __init__(self, peers):
        super().__init__()
        ss.verify(peers)
        self.peers = nn.ModuleDict(peers)
        self.eval().requires_grad_(False)

    def initial_state(self, batch):
        return ss.begin(self.peers, batch)

    def forward(self, x, *state):
        return ss.render(self.peers, None, x, state or self.initial_state(x.size(0)))


def interface(model, count):
    if type(count) is not int or count not in SIZES:
        raise ValueError("Use a supported fixed number of consecutive hops")
    if type(model) not in (Original, bank.StreamingRemix, periodic.StreamingRemix, spill.StreamingRemix,
                           allocation.StreamingRemix):
        raise ValueError("Expected the original specialists, adaptive, periodic, spill or allocation filters")
    contract = one.interface(model, type(model))
    contract["input_shapes"][0][-1] = contract["output_shapes"][0][-1] = HOP*count
    if type(model) is not Original:
        contract["output_names"].insert(1, "original_chunk")
        contract["output_shapes"].insert(1, [1,4,2,HOP*count])
    return contract


def architecture(model):
    if type(model) is Original:
        return dict(schema="independent-specialists", arm="release", hop=HOP,
                    algorithmic_latency_samples=256, lookahead_added_samples=0)
    families = (bank,periodic,spill,allocation)
    family = next((x for x in families if type(model) is x.StreamingRemix),None)
    if family is None:
        raise ValueError("Unsupported file filter")
    return family.inspect_adapter(model.adapter, model.adapter.arm)


def analysis_indices(size, count):
    return (torch.arange(count)[:,None]*HOP + torch.arange(size)).flatten()


class Chunk(nn.Module):
    """Batch the transforms while preserving the order of each recurrent state."""
    def __init__(self, model, count):
        super().__init__()
        interface(model, count)
        self.count = count
        self.peers = copy.deepcopy(model.peers).cpu().eval().requires_grad_(False)
        replace_rmsnorm_layers(self.peers)
        self.original = type(model) is Original
        if not self.original:
            self.adapter = copy.deepcopy(model.adapter).cpu().eval().requires_grad_(False)
            self.mix = periodic.mix if type(model) is periodic.StreamingRemix else bank.mix
        self.register_buffer("short_idx", analysis_indices(1024, count))
        self.register_buffer("long_idx", analysis_indices(4096, count))

    def forward(self, x, *s):
        n = self.count
        drums, bass, vocals = self.peers.values()
        short = torch.cat((s[0],x),-1)
        extended = torch.cat((s[5],x),-1)
        voice = torch.cat((s[9],x),-1)
        raw = short.index_select(-1,self.short_idx).reshape(1,2,n,1024)
        long = extended.index_select(-1,self.long_idx).reshape(1,2,n,4096)
        spec = ss._RFFT1024.apply((raw*drums.analysis_window).reshape(2*n,1024)).reshape(1,2,n,513,2)
        wide = ss._RFFT4096.apply((long*bass.long_analysis_window).reshape(2*n,4096)).reshape(1,2,n,2049,2)
        high = ss.carrier_features(spec)
        p = wide[...,0].square()+wide[...,1].square()
        norm = p.mean((1,3),keepdim=True).clamp_min(1.e-8).sqrt()
        low = torch.log1p((p+1.e-12).sqrt()/norm).permute(0,2,1,3)
        d,dl,dg,context = ss.encode(drums,high,None,s[1],s[2])
        b,bl,bg,_ = ss.encode(bass,high,low,s[6],s[7])
        v,vl,vg,_ = ss.encode(vocals,high,None,s[10],s[11])
        bands = (d,b,v)
        wav = raw[...,-256:].permute(0,2,1,3).reshape(1,n,512)
        basis = torch.tanh(drums.waveform_encode(wav))
        gates = torch.sigmoid(drums.waveform_gates(context))
        waves = drums.waveform_decode(basis*gates).reshape(1,n,2,256).permute(0,2,1,3)
        decoded,dt = overlap_frames(waves[:,None]*drums.synthesis.window,s[4])
        sources,tail = [],[]
        for idx,(peer,features,prior) in enumerate(zip(self.peers.values(),bands,(s[3],s[8],s[12]),strict=True)):
            mask = peer.backbone.decode_masks(features)
            z = ss.masked_carrier(mask,spec,export=True)
            samples = ss._IRFFT1024.apply(z.reshape(2*n,513,2))
            crop = samples[...,768:].reshape(1,1,2,n,256)
            a,t = overlap_frames(crop*peer.synthesis.spectral_window,prior)
            a = a/peer.synthesis.spectral_denominator.repeat(n)
            sources.append((a+decoded if idx==0 else a)[:,0])
            tail.append(t)
        dry = short[...,768:768+HOP*n]
        originals = ss.combine(dry,sources)
        next_states = (short[...,-896:],dl,dg,tail[0],dt,extended[...,-3968:],bl,bg,tail[1],
                       voice[...,-896:],vl,vg,tail[2])
        if self.original:
            return originals,*next_states
        final,*extra = self.mix(self.adapter,bands,dry,originals,*s[13:])
        return final,originals,*next_states,*extra


def export_bytes(model, count):
    """Create an in-memory graph. Validate every input and output, including the state shapes."""
    import onnx
    contract = interface(model,count)
    info = architecture(model)
    if any(t.is_floating_point() and (t.dtype!=torch.float32 or not torch.isfinite(t).all())
           for t in model.state_dict().values()):
        raise ValueError("The file model must have finite FP32 weights")
    before = model_state_sha256(model)
    devices = sorted({p.device.index for p in model.parameters() if p.is_cuda})
    with torch.random.fork_rng(devices=devices),torch.no_grad():
        graph = Chunk(model,count).eval()
        fake = tuple(torch.zeros(s,dtype=torch.float32) for s in contract["input_shapes"])
        blob = io.BytesIO()
        torch.onnx.export(graph,fake,blob,input_names=contract["input_names"],
                          output_names=contract["output_names"],opset_version=17,dynamo=False)
        parsed = onnx.load_model_from_string(blob.getvalue())
    if model_state_sha256(model)!=before:
        raise ArithmeticError("Export mutated the source model")
    meta = dict(schema=SCHEMA,model_sha256=before,architecture=info,rate=44100,hops=count,
                chunk_samples=HOP*count,alignment_samples=HOP,flush_hops=1,interface=contract,
                file_playback=True,native_host_qualified=False)
    onnx.helper.set_model_props(parsed,{"stemgenrt.experimental":json.dumps(meta,sort_keys=True)})
    onnx.checker.check_model(parsed,full_check=True)
    for side in ("input","output"):
        nodes = list(getattr(parsed.graph,side))
        shapes = [[dim.dim_value for dim in v.type.tensor_type.shape.dim] for v in nodes]
        if ([v.name for v in nodes]!=contract[side+"_names"] or shapes!=contract[side+"_shapes"]
                or any(v.type.tensor_type.elem_type!=onnx.TensorProto.FLOAT for v in nodes)):
            raise ArithmeticError("Export changed the file interface")
    return parsed.SerializeToString(),meta


def export_fp32(model, count, destination):
    path = Path(destination)
    if path.exists() or path.is_symlink():
        raise ValueError("Use a new path for the experimental graph")
    data,meta = export_bytes(model,count)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("xb") as out:
        out.write(data)
    return dict(**meta,onnx_sha256=sha(path),bytes=len(data))


def load_fitted(plan_path, digest, endpoint_digest, arm):
    """Only load a saved endpoint from a supported experiment with a matching plan."""
    from . import adaptive_remix_export, periodic_remix_export, spill_remix_export, allocation_remix_export
    from .peer_readout_training import read
    plan = Path(plan_path)
    records = plan.resolve().parent/"records"
    if sha(plan)!=digest or sha(records/"endpoint.json")!=endpoint_digest:
        raise ValueError("Mismatched plan or endpoint")
    config = read(plan)
    modules = {bank.SCHEMA:adaptive_remix_export,periodic.SCHEMA:periodic_remix_export,
               spill.SCHEMA:spill_remix_export,allocation.SCHEMA:allocation_remix_export}
    if config.get("schema") not in modules:
        raise ValueError("Unsupported source model")
    loader = modules[config["schema"]]
    model = loader.load_fitted(config,records,digest,"joint" if arm=="release" else arm)
    return Original(model.peers) if arm=="release" else model


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan",required=True,type=Path)
    parser.add_argument("--sha256",required=True)
    parser.add_argument("--endpoint-sha256",required=True)
    parser.add_argument("--arm",required=True)
    parser.add_argument("--hops",required=True,type=int,choices=SIZES)
    parser.add_argument("--destination",type=Path,required=True)
    args = parser.parse_args()
    model = load_fitted(args.plan,args.sha256,args.endpoint_sha256,args.arm)
    print(json.dumps(export_fp32(model,args.hops,args.destination),indent=2))


if __name__=="__main__":
    main()
