"""Pack the three existing short-hop separators into one little-endian FP32 stream.

This format contains only the workers. The existing transfer head travels
separately. A caller must authenticate both files before initializing a host.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np
import torch
from torch import nn


NAMES=("drums","bass","vocals")
FULL=(0,4,8,12,16,20,24,32,40,48,64,80,96,128,160,192,240,288,352,416,513)
BASS=(0,1,2,3,4,6,8,12,16,24,32,48,64,96,160,256,384,513)
MAGIC=b"STEM128F"
VERSION=1
ROLES=((FULL,96,192,1024,256),(BASS,80,160,4096,0),(FULL,96,192,1024,0))


def need(condition,reason):
    if not condition:
        raise ValueError(reason)


class Packed:
    """Byte order and all matrix dimensions are explicit."""
    def __init__(self):
        self.data=bytearray(MAGIC)
        self.matrix_count=0
        self.weights=0
        self.integer(VERSION)

    def integer(self,value):
        self.data+=struct.pack("<I",value)

    def array(self,x,size):
        t=x.detach().cpu().numpy() if isinstance(x,torch.Tensor) else np.asarray(x)
        need(t.size==size and t.dtype==np.float32 and np.isfinite(t).all(),"Bad worker array")
        self.data+=t.astype("<f4",copy=False).tobytes(order="C")

    def linear(self,matrix,bias,inputs,outputs):
        need(tuple(matrix.shape)==(outputs,inputs),"Bad packed affine geometry")
        if bias is None:
            bias=np.zeros(outputs,dtype=np.float32)
        need(tuple(bias.shape)==(outputs,),"Bad packed bias")
        self.integer(inputs)
        self.integer(outputs)
        self.array(matrix,inputs*outputs)
        self.array(bias,outputs)
        self.matrix_count+=1
        self.weights+=inputs*outputs

    def layer(self,layer,inputs,outputs):
        need(type(layer) is nn.Linear,"Bad projection")
        self.linear(layer.weight,layer.bias,inputs,outputs)

    def gru(self,layer,width):
        need(type(layer) is nn.GRU and layer.input_size==layer.hidden_size==width
             and layer.batch_first and layer.num_layers==1 and not layer.bidirectional
             and layer.bias and not layer.dropout,"Expected one causal GRU")
        self.linear(layer.weight_ih_l0,layer.bias_ih_l0,width,3*width)
        self.linear(layer.weight_hh_l0,layer.bias_hh_l0,width,3*width)

    def norm(self,norm,size):
        need(type(norm) is nn.RMSNorm and norm.eps==1.e-6 and norm.normalized_shape==(size,),
             "Changed RMS normalization")
        self.array(norm.weight,size)

    def grouped(self,blocks,groups,edges,nb,inputs,outputs):
        need(len(blocks)==len(groups),"Unmatched band groups")
        cursor=0
        for layer,(first,last,width) in zip(blocks,groups,strict=True):
            need(first==cursor and first<last and layer.weight.shape[0]==last-first,
                 "Bad packed band range")
            for i in range(first,last):
                need(edges[i+1]-edges[i]==width,"Bad band extent")
                bias=None if layer.bias is None else layer.bias[i-first]
                self.linear(layer.weight[i-first],bias,inputs(width),outputs(width))
            cursor=last
        need(cursor==nb,"Gap in packed bands")

    def worker(self,name,model):
        role=NAMES.index(name)
        edges,width,global_width,fft,basis=ROLES[role]
        core=model.backbone
        nb=len(edges)-1
        need(tuple(model.sources)==(name,) and core.layers==2 and core.sources==1 and not model.training
             and (tuple(core.edges),core.width,core.global_width,model.feature_n_fft,getattr(model,"waveform_basis",0))
             ==ROLES[role] and model.history_samples==fft-128,"Wrong specialist")
        need(all(t.dtype==torch.float32 and torch.isfinite(t).all() for t in model.state_dict().values()),
             "All worker parameters must be finite FP32")
        self.integer(role)
        self.array(model.analysis_window,1024)
        if fft==4096:
            self.array(model.long_analysis_window,4096)
        need(model.synthesis.spectral_window[0].item()==0., "Wrong spectral endpoint")
        self.array(model.synthesis.spectral_window,256)
        den=model.synthesis.spectral_denominator
        need(bool(torch.all(den>0)) and den[0].item()==1.,"Wrong overlap kernel")
        self.array(den,128)
        self.array(core.band_identity,nb*width)
        self.norm(core.input_norm,width)
        self.grouped(core.encoders,core.groups,edges,nb,lambda w:w*6,lambda w:width)
        if fft==4096:
            ledges=tuple(min(2049,4*k) for k in edges)
            need(tuple(core.long_edges)==ledges,"Changed bass analysis")
            self.grouped(core.long_encoders,core.long_groups,ledges,nb,lambda w:w*2,lambda w:width)
        full=width*nb
        for j in range(2):
            self.gru(core.local[j],width)
            self.norm(core.local_norm[j],width)
            self.layer(core.global_in[j],full,global_width)
            self.gru(core.global_memory[j],global_width)
            self.norm(core.global_norm[j],global_width)
            self.layer(core.global_out[j],global_width,full)
        for i in range(nb):
            self.linear(core.mask_hidden.weight[i],core.mask_hidden.bias[i],width,width)
        self.grouped(core.mask_heads,core.groups,edges,nb,lambda w:width,lambda w:4*w)
        if basis:
            need(model.synthesis.window[0].item()==0., "Wrong waveform endpoint")
            self.array(model.synthesis.window,256)
            self.layer(model.waveform_encode,512,basis)
            self.layer(model.waveform_gates,global_width,basis)
            self.layer(model.waveform_decode,basis,512)
        self.integer(0xface0000+role)


def phases(n,inverse=False):
    """Exact mathematical unit roots, rounded once to binary32."""
    a=np.arange(n,dtype=np.float64)*((2. if inverse else -2.)*np.pi/n)
    return np.stack((np.cos(a),np.sin(a)),axis=-1).astype(np.float32)


@torch.no_grad()
def export(peers,destination,*,roots=phases):
    """Save the trained parameters. This function makes no persistent model changes."""
    need(sys.byteorder=="little" and set(peers.keys())==set(NAMES),"Expected all three workers")
    out=Packed()
    for n,inverse in ((1024,False),(1024,True),(4096,False)):
        phase=roots(n,inverse)
        need(isinstance(phase,np.ndarray) and phase.shape==(n,2) and np.allclose(phase,phases(n,inverse),rtol=0.,atol=1.e-6),
             "Bad Fourier phase table")
        out.array(phase,2*n)
    for name in NAMES:
        out.worker(name,peers[name])
    need(out.matrix_count==227 and out.weights==7_821_376 and len(out.data)==31_560_108,"Incomplete worker inventory")
    out.integer(0x58f158f1)
    path=Path(destination)
    digest=hashlib.sha256(out.data).hexdigest()
    f=path.open("xb")
    try:
        with f:
            f.write(out.data)
        need(fingerprint(path)==digest,"Worker stream changed")
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return dict(schema=VERSION,frames=128,rate=44100,sha256=digest,bytes=len(out.data),
                matrix_count=out.matrix_count,weights=out.weights)


BUNDLE = "stemgenrt-native-three-workers-v1"
CONTRACT = dict(input_channels=2, tracks=1, stem_order=[*NAMES, "other"],
                frames=128, rate=44100, alignment=127, delay=255, extra_lookahead=0,
                graph_states=15, state_values=30688, host_qualified=False)


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_bundle(folder, expected_sha256):
    """Verify the supplied manifest digest and both files on the control thread.

    Obtain expected_sha256 from the original trusted export receipt. Use a
    protected directory so the verified content cannot change before loading.
    """
    base = Path(folder).absolute()
    need(base.resolve()==base and base.is_dir(), "Expected an unaliased bundle directory")
    files = {"network.dat", "head.dat", "manifest.json"}
    need({v.name for v in base.iterdir()}==files and
         all((base/name).is_file() and not (base/name).is_symlink() for name in files),
         "Unexpected bundle entries")
    block = (base/"manifest.json").read_bytes()
    need(hashlib.sha256(block).hexdigest()==expected_sha256, "Manifest checksum mismatch")
    data = json.loads(block)
    need(data["format"]==BUNDLE and data["contract"]==CONTRACT, "Wrong streaming interface")
    need(set(data["workers"])==set(NAMES) and data["arm"] in ("joint","local","strict"),
         "Wrong worker set or transfer")
    for file in ("network.dat", "head.dat"):
        info = data["files"][file]
        need((base/file).stat().st_size==info["bytes"] and fingerprint(base/file)==info["sha256"],
             "Native parameters differ from the trusted export")
    return data


@torch.no_grad()
def export_bundle(model, destination):
    """Write a new, complete native deployment with the checked CPU phase tables.

    This supports the band-state transfer model with independent recurrent
    workers. An inter-layer exchange, additional inference pass or a different
    specialist configuration requires its own host.
    """
    from .band_state_remix_export import native_bytes
    from .fixed_fourier import response
    from ._export.helpers import model_state_sha256

    folder = Path(destination).absolute()
    need(folder.resolve()==folder, "Expected a new unaliased directory")
    # Validate the complete model and bind the correction to those workers.
    blob, head = native_bytes(model)
    need(head["workers"]=={k:model_state_sha256(model.peers[k]) for k in NAMES},
         "Incorrect worker identities")
    folder.mkdir(parents=True, exist_ok=False)
    created = []
    try:
        network = export(model.peers,folder/"network.dat",roots=response)
        created.append(folder/"network.dat")
        need(head["workers"]=={k:model_state_sha256(model.peers[k]) for k in NAMES}
             and head["adapter_sha256"]==model_state_sha256(model.adapter),
             "Model changed during export")
        def write_new(name, content):
            path = folder/name
            with path.open("xb") as stream:
                created.append(path)
                stream.write(content)
        write_new("head.dat",blob)
        files = {"network.dat":network,
                 "head.dat":dict(sha256=head["sha256"],bytes=head["bytes"])}
        data = dict(format=BUNDLE,contract=CONTRACT,workers=head["workers"],
                    arm=head["arm"],adapter=head["adapter_sha256"],files=files)
        doc = (json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
        write_new("manifest.json",doc)
        digest = hashlib.sha256(doc).hexdigest()
        need(verify_bundle(folder,digest)==data, "Failed to verify deployment bundle")
        return dict(manifest_sha256=digest,**data)
    except BaseException:
        for path in reversed(created):
            path.unlink(missing_ok=True)
        if not any(folder.iterdir()):
            folder.rmdir()
        raise
