"""Partition a trusted, joint 13-state FP32 mask export for two parallel stages.

Only the recorded joint, contextual, phase-coherent, polarity-trained, matrix and fader masks are accepted.
The children retain original nodes, tensors and names. Each call reads a
single immutable state bank and commits the next bank after final assembly.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

STEMS = ("drums", "bass", "vocals")
STATES = tuple(f"{s}_{kind}" for s in STEMS for kind in (
    "audio_history","local_hidden","global_hidden","spectral_numerator_tail","waveform_numerator_tail")
    if kind!="waveform_numerator_tail" or s=="drums")
INPUTS = ("audio_chunk",*STATES)
OUTPUTS = ("separated_chunk",*("next_"+s for s in STATES))
SCHEMAS = {"experimental-mask-competition-fp32-v1":"stereo-mask-competition-v1",
           "experimental-contextual-masks-fp32-v1":"contextual-stereo-masks-v1",
           "experimental-coherent-masks-fp32-v1":"phase-coherent-stereo-masks-v1",
           "experimental-coded-masks-fp32-v1":"coded-stereo-masks-v1",
           "experimental-matrix-masks-fp32-v1":"matrix-stereo-masks-v1",
           "experimental-fader-masks-fp32-v1":"fader-stereo-masks-v1"}
STAGES = ((0,1,2),(3,4,5),(6,))


def require(ok,why):
    if not ok:
        raise ValueError(why)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def shape(value):
    from onnx import TensorProto
    tensor = value.type.tensor_type
    require(tensor.elem_type==TensorProto.FLOAT and tensor.HasField("shape"),
            "The scheduling interface requires FP32 tensors of known rank")
    dims = [a.dim_value for a in tensor.shape.dim]
    require(dims and min(dims)>0,"Expected static positive sizes")
    return dims


def validate(model):
    from onnx import AttributeProto, TensorProto, checker
    g = model.graph
    require(not g.sparse_initializer and not model.functions and not model.training_info,
            "Expected a self-contained inference model")
    require(all(t.data_location!=TensorProto.EXTERNAL for t in g.initializer),
            "External initializers are unsupported")
    require(all(n.domain in ("","ai.onnx") and all(a.type not in (AttributeProto.GRAPH,AttributeProto.GRAPHS)
                for a in n.attribute) for n in g.node),"Expected the exported single graph")
    checker.check_model(model,full_check=True)
    metadata = [p.value for p in model.metadata_props if p.key=="stemgenrt.experimental"]
    require(len(metadata)==1,"Missing experimental export metadata")
    meta = json.loads(metadata[0])
    schema = meta.get("schema")
    arch = meta.get("architecture",{})
    require(schema in SCHEMAS and arch.get("schema")==SCHEMAS[schema] and arch.get("arm")=="joint"
            and arch.get("source_order")==[*STEMS,"other"] and arch.get("hop")==128
            and arch.get("rate")==44100 and arch.get("additional_state_floats")==0
            and arch.get("lookahead_added_samples")==0,"Expected a joint, one-hop mask graph")
    require(tuple(w.name for w in g.input)==INPUTS and tuple(w.name for w in g.output)==OUTPUTS,
            "Unexpected inputs or state order")
    ins,outs = [shape(x) for x in g.input],[shape(x) for x in g.output]
    require(ins[0]==[1,2,128] and outs[0]==[1,4,2,128] and ins[1:]==outs[1:],
            "Unexpected hop or state sizes")
    require(meta.get("interface")==dict(input_names=list(INPUTS),output_names=list(OUTPUTS),
            input_shapes=ins,output_shapes=outs,state_names=list(STATES)),"Interface metadata mismatch")
    return meta


def layout(model):
    """Find the first exchange boundary by tracing the three sets of private state."""
    graph = model.graph
    # Only audio and the short Drums history are inputs shared by all encoders.
    private = (None,None,0,0,0,0,1,1,1,1,2,2,2,2)
    groups = {k:set() if owner is None else {owner} for k,owner in zip(INPUTS,private,strict=True)}
    weights = {w.name for w in graph.initializer}
    groups.update((w,set()) for w in weights)
    source = {}
    for i,node in enumerate(graph.node):
        touched = set().union(*(groups[w] for w in node.input if w))
        for w in node.output:
            if w:
                require(w not in groups,"Repeated value name")
                groups[w],source[w] = touched,i

    def original(w,op):
        require(w in source and graph.node[source[w]].op_type==op,
                "Expected the original FP32 residual operations")
        return graph.node[source[w]]

    join = original(OUTPUTS[0],"Concat")
    require(len(join.input)==4,"Expected four stems")
    waves = [original(w,"Unsqueeze").input[0] for w in join.input]
    sub = original(waves[3],"Sub")
    total = original(sub.input[1],"Add")
    require(total.input[1]==waves[2] and list(original(total.input[0],"Add").input)==waves[:2],
            "Expected exact Drums, Bass, Vocals summation order")
    tails = [f"next_{k}_spectral_numerator_tail" for k in STEMS]
    first = [[w for w in OUTPUTS if w.startswith("next_"+s+"_") and w not in tails] for s in STEMS]
    require(all(groups[w]=={0,1,2} for w in tails),"The three masks must exchange messages")
    seen,short = set(),set()

    def boundary(name):
        if name not in source or name in seen:
            return
        seen.add(name)
        branches = groups[name]
        if len(branches)==1:
            owner = next(iter(branches))
            if name not in first[owner]:
                first[owner].append(name)
            return
        node = graph.node[source[name]]
        if not branches and node.op_type=="DFT":
            short.add(name)
            return
        for x in node.input:
            boundary(x)

    for w in (OUTPUTS[0],*tails):
        boundary(w)
    require(len(short)==1,"Expected a single common Fourier carrier")
    first[0].extend(sorted(short))
    require(all(groups[w]<={i} for i,outputs in enumerate(first) for w in outputs),
            "A private encoder read another specialist's state")
    second = [[x,y] for x,y in zip(waves[:3],tails,strict=True)]
    leaves = first+second+[[OUTPUTS[0]]]
    outputs = sum(leaves,[])
    require(set(outputs)>=set(OUTPUTS) and len(set(outputs))==len(outputs),
            "Each intermediate or state needs exactly one writer")

    def close(names,previous):
        inputs,constants,nodes = set(),set(),set()
        todo = list(names)
        while todo:
            key = todo.pop()
            if not key:
                continue
            if key in weights:
                constants.add(key)
            elif key in INPUTS or key in previous:
                inputs.add(key)
            else:
                i = source[key]
                if i not in nodes:
                    todo.extend(graph.node[i].input)
                    nodes.add(i)
        require(inputs and nodes and not set(names)&inputs,"Invalid phase boundary")
        return dict(inputs=sorted(inputs),outputs=names,nodes=sorted(nodes),constants=constants)

    work = []
    previous = set()
    for stage in STAGES:
        work.extend(close(leaves[i],previous) for i in stage)
        previous.update(w for i in stage for w in leaves[i])
    require(set.union(*(set(j["nodes"]) for j in work))==set(range(len(graph.node))),
            "A parent operation was lost")
    transforms = [sum(graph.node[i].op_type=="DFT" for i in task["nodes"]) for task in work]
    require(transforms==[1,2,1,1,1,1,0],"Unexpected transform ownership")
    return work


def children(parent,work):
    import onnx
    graph = parent.graph
    annotated = onnx.shape_inference.infer_shapes(parent,strict_mode=True,data_prop=True).graph
    info = {entry.name:entry for entry in [*annotated.input,*annotated.output,*annotated.value_info]}
    artifacts = []
    for i,part in enumerate(work):
        def tensors(side):
            values = []
            for key in part[side]:
                require(key in info,"Missing intermediate type")
                values.append(onnx.helper.make_tensor_value_info(key,onnx.TensorProto.FLOAT,shape(info[key])))
            return values
        sub = onnx.ModelProto()
        sub.ir_version = parent.ir_version
        sub.opset_import.extend(parent.opset_import)
        sub.producer_name = "StemgenRT experimental mask scheduler"
        nodes = [graph.node[j] for j in part["nodes"]]
        constants = [x for x in graph.initializer if x.name in part["constants"]]
        sub.graph.CopyFrom(onnx.helper.make_graph(nodes,f"stage_{i}",tensors("inputs"),tensors("outputs"),
                                                 initializer=constants))
        onnx.checker.check_model(sub,full_check=True)
        for old,current in ((nodes,sub.graph.node),(constants,sub.graph.initializer)):
            require(all(a.SerializeToString()==b.SerializeToString() for a,b in zip(old,current,strict=True)),
                    "Node or initializer changed during partition")
        artifacts.append(sub.SerializeToString())
    return artifacts


def preflight(parent,parts,work):
    """Check every output and state against the parent before creating files."""
    import numpy as np
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    def create(raw):
        runner = ort.InferenceSession(raw,sess_options=options,providers=["CPUExecutionProvider"])
        require(runner.get_providers()==["CPUExecutionProvider"],"Expected CPU synthetic playback")
        return runner

    reference = create(parent)
    jobs = [create(x) for x in parts]
    rng = np.random.default_rng(20261214)
    zero = {x.name:np.zeros(x.shape,np.float32) for x in reference.get_inputs()[1:]}
    state = zero
    saved = None
    for i in range(16):
        if i==8:
            state = saved
        elif i==11:
            state = zero
        audio = rng.standard_normal((1,2,128),dtype=np.float32)*.05
        if i in (0,7,11,15):
            audio.fill(0.)
        before = dict(audio_chunk=audio,**state)
        target = reference.run(None,before)
        store = before.copy()
        for stage in STAGES:
            generated = {}
            for index in stage:
                task = work[index]
                new = jobs[index].run(task["outputs"],{k:store[k] for k in task["inputs"]})
                generated.update(zip(task["outputs"],new,strict=True))
            store.update(generated)
        for k,expected in zip(OUTPUTS,target,strict=True):
            actual = store[k]
            require(np.isfinite(actual).all() and expected.dtype==actual.dtype==np.float32
                    and expected.shape==actual.shape and expected.tobytes()==actual.tobytes(),
                    f"Changed FP32 output {k} at synthetic hop {i}")
        state = {name:store["next_"+name] for name in STATES}
        if i==3:
            saved = {k:v.copy() for k,v in state.items()}
    return dict(calls=16,states=len(STATES),provider="CPUExecutionProvider",runtime=ort.__version__,
                equal_bytes=True,includes_restore=True,includes_reset=True)


def partition(source,destination,sha256):
    """Require a trusted parent SHA-256, create a new directory, and return its inventory."""
    import onnx
    source,destination = Path(source),Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    raw = source.read_bytes()
    require(digest(raw)==sha256,"Parent SHA-256 mismatch")
    parent = onnx.load_model_from_string(raw)
    meta = validate(parent)
    work = layout(parent)
    graphs = children(parent,work)
    checks = preflight(raw,graphs,work)
    manifest = dict(schema="mask-worker-layout-v1",parent_sha256=sha256,parent_schema=meta["schema"],
            interface=meta["interface"],stages=[list(stage) for stage in STAGES],tasks=[],
            weights_and_training_unchanged=True,preflight=checks,native_host_qualified=False)
    for i,(data,job) in enumerate(zip(graphs,work,strict=True)):
        manifest["tasks"].append(dict(file=f"{i}.onnx",sha256=digest(data),bytes=len(data),
                worker=STEMS[i%3] if i<6 else "bass",nodes=len(job["nodes"]),
                inputs=job["inputs"],outputs=job["outputs"]))
    require(source.read_bytes()==raw,"The source changed while verifying the partitions")
    destination.mkdir(parents=True)
    for row,data in zip(manifest["tasks"],graphs,strict=True):
        with (destination/row["file"]).open("xb") as handle:
            handle.write(data)
    with (destination/"manifest.json").open("x") as f:
        json.dump(manifest,f,indent=2,sort_keys=True)
        f.write("\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("destination",type=Path)
    parser.add_argument("--sha256",required=True)
    args = parser.parse_args()
    print(json.dumps(partition(args.source,args.destination,args.sha256),sort_keys=True))


if __name__=="__main__":
    main()
