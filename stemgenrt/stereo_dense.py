"""Deterministic constant encodings. No examples, fitting, training or calibration."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import onnx
from onnx import helper, numpy_helper

PROFILES=("Global16","Dense16","Dense12","Dense8")
DOMAIN="local.stemgenrt.stereo_dense"
GEOMETRY={"drums":(20,192,26,2905024),"bass":(17,160,39,2024640),"vocals":(20,192,23,2593728)}


def require(ok,what):
    if not ok:
        raise ValueError(what)


def fingerprint(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def pack_matrix(w,bits):
    """Return the tiled bytes, exact dequantization units and expanded coefficients."""
    require(type(bits)is int and bits in (16,12,8) and sys.byteorder=="little","Unexpected encoding")
    require(w.ndim==3 and w.dtype==np.float32 and np.isfinite(w).all(),"Expected finite FP32")
    groups,k,n=w.shape
    require(1<=groups<=20 and 1<=k<=1920 and 1<=n<=1920,"Invalid projection")
    stride=(n+15)&~15
    unit=np.ones((groups,stride),np.float32)
    if bits==16:
        with np.errstate(over="ignore"):
            data=w.astype("<f2")
        require(np.isfinite(data).all(),"Overflow when encoding binary16")
        expanded=data.astype("<f4")
        codes=data.view("<u2")
    else:
        bound=(1<<(bits-1))-1
        # One exact binary multiplier per output, shared by all input rows.
        maximum=np.max(np.abs(w.astype(np.float64)),axis=1)
        exponent=np.ceil(np.log2(np.where(maximum==0.,1.,maximum/bound)))
        require(np.logical_and(-110<=exponent,exponent<=110).all(),"Power outside the supported range")
        unit[:,:n]=np.exp2(exponent).astype("<f4")
        v=np.rint(w/unit[:,:n][:,None,:])
        require(np.isfinite(v).all() and np.max(np.abs(v))<=bound,"Weight outside the signed range")
        codes=v.astype("<i2")
        expanded=codes.astype("<f4")*unit[:,:n][:,None,:]
    words=np.pad(codes,((0,0),(0,0),(0,stride-n)))
    pieces=[np.ascontiguousarray(row[:,c:c+64]).reshape(-1,16)
            for row in words for c in range(0,stride,64)]
    tiles=np.concatenate(pieces)
    if bits==16:
        packed=tiles.view('u1').ravel()
    elif bits==8:
        packed=tiles.astype("i1").view('u1').ravel()
    else:
        first=tiles[:,:8].astype("<u2") & 4095
        second=tiles[:,8:].astype("<u2") & 4095
        pairs=(first|((second&15)<<12)).view('u1')
        packed=np.concatenate((pairs,(second>>4).astype('u1')),1).ravel()
    require(packed.shape==(groups*k*stride*bits//8,),"Packed byte count")
    require(np.isfinite(expanded).all(),"Non-finite expanded weight")
    return packed,unit,np.ascontiguousarray(expanded)


def decode(packed,unit,k,n,bits):
    """Check the byte stream separately before rewriting the graph."""
    require(type(bits) is int and bits in (8,12,16), "Unknown storage width")
    require(type(k) is int and type(n) is int and 1<=k<=1920 and 1<=n<=1920, "Invalid matrix size")
    require(unit.ndim==2 and 1<=unit.shape[0]<=20 and unit.dtype==np.float32
            and np.isfinite(unit).all() and (unit>0.).all(), "Invalid unit")
    groups,stride=unit.shape
    require(stride==((n+15)&~15) and (unit[:,n:]==1.).all(),"Padded scale mismatch")
    if bits==16:
        # The native half-precision path has no separate scale multiply.
        require((unit==1.).all(),"Binary16 requires an identity scale")
    else:
        mantissa,exponent=np.frexp(unit)
        require((mantissa==.5).all() and (exponent>=-109).all() and (exponent<=111).all(),
                "Expected a supported power-of-two scale")
    require(packed.dtype==np.uint8 and packed.shape==(groups*k*stride*bits//8,),"Incorrect storage")
    if bits==16:
        rows=packed.view("<f2").astype("<f4")
    elif bits==8:
        rows=packed.view("i1").astype("<f4")
    elif bits==12:
        parts=packed.reshape(-1,24).astype(np.int32)
        values=parts[:,:16:2]+parts[:,1:16:2]*256
        combined=np.concatenate((values%4096,parts[:,16:]*16+values//4096),1)
        rows=np.where(combined<2048,combined,combined-4096).astype("<f4").ravel()
    else:
        raise ValueError("Unknown packed storage")
    restored=np.empty((groups,k,stride),np.float32)
    start=0
    for group in range(groups):
        for left in range(0,stride,64):
            width=min(64,stride-left)
            end=start+k*width
            restored[group,:,left:left+width]=rows[start:end].reshape(k,width)
            start=end
    require(start==rows.size and not restored[:,:,n:].any(),"Padding or row count mismatch")
    with np.errstate(over="ignore"):
        out=restored[:,:,:n]*unit[:,None,:n]
    require(np.isfinite(out).all(),"Non-finite decoded coefficient")
    return out


def convert(graph,stem,profile,expanded):
    """Operate on a private copy of one validated fixed-transform worker."""
    require(stem in GEOMETRY and profile in PROFILES and type(expanded)is bool,"Invalid worker option")
    bands,hidden,expected,size=GEOMETRY[stem]
    require(not any(q.domain==DOMAIN for q in graph.opset_import),"Already rewritten")
    bits=16 if profile=="Global16" else int(profile[5:])
    body=graph.graph
    weights={t.name:t for t in body.initializer}
    counts={}
    for node in body.node:
        for name in node.input:
            counts[name]=counts.get(name,0)+1
    for val in body.output:
        counts[val.name]=counts.get(val.name,0)+1
    planned=[]
    new_nodes=[]
    touched=set()
    omitted=set()
    for i,node in enumerate(body.node):
        if i in omitted:
            continue
        name=node.name
        global_gate="/global_memory." in name and node.op_type=="Gemm"
        proj=node.op_type=="MatMul" and ("/global_in." in name or "/global_out." in name)
        band=node.op_type=="MatMul" and any(t in name for t in ("/encoders.","/long_encoders.","/mask_hidden/","/mask_heads."))
        wave=node.op_type=="MatMul" and "/waveform_" in name
        if not (global_gate or proj or (profile!="Global16" and (wave or band))):
            new_nodes.append(node)
            continue
        require(not node.domain and name.startswith("/"+stem+"/") and len(node.output)==1,"Changed worker")
        x,w=node.input[:2]
        require(w in weights and counts[w]==1 and w not in touched,"Unsafe shared coefficient")
        source=numpy_helper.to_array(weights[w])
        touched.add(w)
        out=node.output[0]
        bias=None
        if global_gate:
            attrs={a.name:helper.get_attribute_value(a) for a in node.attribute}
            require(len(node.input)==3 and attrs==dict(alpha=1.,beta=1.,transB=1),"Unexpected recurrent projection")
            bias=node.input[2]
            require(source.shape==(3*hidden,hidden),"Wrong hidden size")
            matrix=source.T[None]
            rank=2
        else:
            require(len(node.input)==2 and not node.attribute,"Expected matrix product")
            if band:
                require(source.ndim==3 and source.shape[0]<=bands,"Unexpected band tensor")
                matrix=source
                rank=5
            else:
                require(source.ndim==2,"Expected one matrix")
                matrix=source[None]
                rank=3
                if proj:
                    dims=(hidden//2*bands,hidden)
                    require(source.shape==(dims if "/global_in." in name else dims[::-1]),"Global map")
                    require(i+1<len(body.node),"Missing projection bias")
                    add=body.node[i+1]
                    require(counts[out]==1 and not add.domain and add.op_type=="Add" and not add.attribute
                            and len(add.input)==2 and add.input[1]==out and len(add.output)==1,"Expected projection bias")
                    bias=add.input[0]
                    out=add.output[0]
                    omitted.add(i+1)
                else:
                    require(wave and stem=="drums","Unknown waveform branch")
        groups,k,n=matrix.shape
        packed,unit,full=pack_matrix(matrix,bits)
        require(decode(packed,unit,k,n,bits).tobytes()==full.tobytes(),"Storage replay")
        delta=np.abs(matrix.astype('d')-full)
        planned.append(dict(name=name,geometry=[groups,k,n,rank,bits],raw=fingerprint(matrix),packed=fingerprint(packed),
                            expanded=fingerprint(full),scale=fingerprint(unit),values=matrix.size,bytes=packed.size,
                            max_error=float(delta.max()),rms=float(np.sqrt(np.mean(delta**2)))))
        if expanded:
            restored=full if rank==5 else full[0].T if rank==2 else full[0]
            require(restored.shape==source.shape,"Changed matrix shape")
            weights[w].CopyFrom(numpy_helper.from_array(restored,name=w))
            continue
        weights[w].CopyFrom(numpy_helper.from_array(packed,name=w))
        scale=w+"_unit"
        require(scale not in weights and scale not in counts,"Duplicate scale")
        body.initializer.append(numpy_helper.from_array(unit.ravel(),name=scale))
        if bias is not None:
            require(bias in weights and weights[bias].dims==[n] and groups==1 and n%16==0,"Bias layout")
            b=numpy_helper.to_array(weights[bias])
            require(b.dtype==np.float32 and np.isfinite(b).all(),"Invalid bias")
        else:
            bias=w+"_neutral"
            require(bias not in weights and bias not in counts,"Duplicate zero vector")
            body.initializer.append(numpy_helper.from_array(np.zeros(unit.size,np.float32),name=bias))
        new_nodes.append(helper.make_node("BandProjection",[x,w,scale,bias],[out],domain=DOMAIN,
                                          name=name,geometry=[groups,k,n,rank,bits]))
    if profile=="Global16":
        expected=8
        size=1177600 if stem=="bass" else 1916928
    require(len(planned)==len(touched)==expected and sum(a["values"] for a in planned)==size,
            "Incomplete coefficient set")
    if not expanded:
        del body.node[:]
        body.node.extend(new_nodes)
        graph.opset_import.append(helper.make_opsetid(DOMAIN,1))
    onnx.checker.check_model(graph)
    return planned


def export_workers(source, destination, profile, *, expanded=False):
    """Encode the three original fixed-transform workers. Preserve all sources."""
    from . import fixed_fourier as fft

    require(profile in PROFILES and type(expanded) is bool, "Invalid worker option")
    source, destination = Path(source), Path(destination)
    if destination.exists() or destination.is_symlink():
        raise ValueError("Choose a new output directory")
    if fft.digest(source.read_bytes()) != fft.PARENT:
        raise ValueError("Expected the original independent FP32 model")
    destination.parent.mkdir(parents=True, exist_ok=True)
    result = {}
    records = []
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        root = Path(tmp)/"original"
        parent = fft.export_workers(source,root)
        require(parent["parent_sha256"]==fft.PARENT and len(parent["branches"])==3,
                "Wrong worker set")
        for (stem,count),branch in zip(fft.WORKERS.items(),parent["branches"],strict=True):
            name = stem+".onnx"
            require(branch["path"]==name and branch["state_count"]==count, "Wrong worker")
            raw = (root/name).read_bytes()
            require(fft.digest(raw)==branch["sha256"], "Changed worker")
            graph = onnx.load_model_from_string(raw)
            matrices = convert(graph,stem,profile,expanded)
            result[name] = graph.SerializeToString()
            records.append(dict(path=name,state_count=count,matrices=matrices,
                                fixed_sha256=branch["sha256"],sha256=fft.digest(result[name]),
                                bytes=len(result[name])))
    if fft.digest(source.read_bytes())!=fft.PARENT:
        raise ValueError("Parent changed during conversion")
    manifest = dict(schema="stereo-projections-v1",parent_sha256=fft.PARENT,
                    runtime=parent["runtime"],profile=profile,expanded=expanded,
                    transform_domain=fft.DOMAIN,transform_sha256=parent["implementation_sha256"],
                    phase_sha256=parent["phase_sha256"],domain=None if expanded else DOMAIN,
                    implementation_sha256=fft.digest(Path(__file__).with_suffix(".h").read_bytes()),
                    branches=records,coefficient_rounding=True,activation_precision="float32",
                    sample_rate=44100,hop_samples=128,added_delay_samples=0,additional_states=0,
                    deployment_qualified=False)
    destination.mkdir()
    for name,content in result.items():
        with (destination/name).open("xb") as f:
            f.write(content)
    with (destination/"manifest.json").open("x",encoding="utf8") as f:
        f.write(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",required=True)
    parser.add_argument("--destination",required=True)
    parser.add_argument("--profile",choices=PROFILES,required=True)
    parser.add_argument("--expanded",action="store_true",
                        help="Run the same rounded weights through FP32 projections for comparison")
    args = parser.parse_args()
    receipt = export_workers(args.source,args.destination,args.profile,expanded=args.expanded)
    print(json.dumps(receipt,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
