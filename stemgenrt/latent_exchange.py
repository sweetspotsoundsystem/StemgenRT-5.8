"""Exchange previous-hop frequency information between two existing recurrent layers.

The queries see the recipient's current first layer. All keys and values
come from the three input state tensors. No worker needs a current output
from another worker. Multi-hop training uses the identical one-hop shift.
"""
from functools import partial
import math

import torch
from torch import nn
from torch.nn import functional as F

from . import recurrent_screen as core
from . import stem_response as paired
from .hop_remix_export import check_inline, emit_inline


model = core.model
native,stream = model.native,model.stream
BANDS,WIDTHS = native.BANDS,native.WIDTHS
SOURCES,H = model.SOURCES,model.H
ALL = sum(BANDS)
KEY = 8
ARMS = ("self","cross")
SCHEMA = "interlayer-band-attention-v1"
BASIS = sum(WIDTHS)*4*KEY
TOTAL = paired.TOTAL_VALUES+BASIS
MULTIPLIES = 4*KEY*sum(model.SIZES)+2*ALL*ALL*KEY


def geometry(arm):
    if arm not in ARMS:
        raise ValueError("Unknown recurrent exchange")
    readout = model.specification("joint")
    live = readout|dict(schema=SCHEMA,arm=arm,readout_arm="joint",
          parameters=readout["parameters"]+BASIS,exchange_parameters=BASIS,
          added_dense_macs_per_hop=readout["added_dense_macs_per_hop"]+MULTIPLIES,
          exchange_dense_macs_per_hop=MULTIPLIES,exchange_width=KEY,exchange_queries=ALL,
          exchange_state_indices=list(model.LOCAL),exchange_layer=0,exchange_hop_offset=-1,
          exchange_extra_state=0,exchange_cross_source=arm=="cross",
          exchange_frequency_bias="half-squared-octaves-capped-at-three",
          exchange_between_layers=[0,1],current_worker_dependency=False)
    return dict(arm=arm,live=live,trainable=TOTAL,worker_parameters=paired.WORKER_VALUES,
                adapter_parameters=paired.HEAD_VALUES,extra_live_parameters=BASIS,
                independent_stereo_input=True,extra_inputs=0)


def coordinates(index,arm):
    """Supply frequency distances in physical units across the unequal worker grids."""
    if arm not in ARMS or type(index) is not int or not 0<=index<len(SOURCES):
        raise ValueError("Expected one of the registered worker grids")
    axes = [[math.log2((a+b)*.5) for a,b in zip(edges[:-1],edges[1:],strict=True)]
            for edges in native.EDGES]
    offset = torch.tensor([[max(-4.5,-.5*(f-g)**2) for axis in axes for g in axis]
                           for f in axes[index]],dtype=torch.float32)
    allowed = torch.tensor([arm=="cross" or i==index for i,axis in enumerate(axes) for _ in axis],
                           dtype=torch.bool)
    return offset,allowed


class Bridge(nn.Module):
    """A fixed-size recurrent residual with a separate projection for each worker."""
    def __init__(self,arm):
        super().__init__()
        self.arm = arm
        self.query = nn.ModuleList(nn.Linear(w,KEY,bias=False) for w in WIDTHS)
        self.send = nn.ModuleList(nn.Linear(w,2*KEY,bias=False) for w in WIDTHS)
        self.receive = nn.ModuleList(nn.Linear(KEY,w,bias=False) for w in WIDTHS)
        for i,layer in enumerate(self.receive):
            # Both controls begin as the identical model, for every possible input.
            nn.init.zeros_(layer.weight)
            offset,allowed = coordinates(i,arm)
            self.register_buffer(f"offset_{i}",offset,persistent=False)
            self.register_buffer(f"allowed_{i}",allowed,persistent=False)

    def listen(self,i,current,keys,values):
        queries = self.query[i](current)*(KEY**-.5)
        logits = torch.matmul(queries,keys.transpose(-1,-2))+getattr(self,f"offset_{i}")
        if self.arm=="self":
            logits = torch.where(getattr(self,f"allowed_{i}"),logits,torch.finfo(logits.dtype).min)
        weights = torch.softmax(logits,-1)
        message = torch.matmul(weights,values)
        return current+self.receive[i](message)

    def forward(self,peers,features,low,states,*,export=False,return_memory=False,return_local=False):
        if return_local and not return_memory:
            raise ValueError("Local sequences require the matching global sequences")
        batch = features.size(0)
        workers,delayed = [],[]
        for i,name in enumerate(SOURCES):
            module = peers[name]
            net = module.backbone
            if net.layers!=2:
                raise ValueError("Exchange requires exactly two recurrent layers per worker")
            slot = model.LOCAL[i]
            local,glob = states[slot],states[slot+1]
            encoded = stream.encode_input(module,features,low if i==1 else None)
            bands = net.input_norm(F.silu(encoded)+net.band_identity)
            bands,first_l,first_g,_,_,trajectory = net.temporal_layer(bands,local,glob,0)
            workers.append((net,bands,local,glob,first_l,first_g))
            previous = local[0].reshape(batch,1,BANDS[i],WIDTHS[i])
            # For a one-hop export, keys and values must depend on input states
            # alone. Do not introduce even an empty slice of a current peer.
            if not export:
                previous = torch.cat((previous,trajectory[:,:-1]),dim=1)
            delayed.append(self.send[i](previous))
        keys,values = torch.cat(delayed,2).split(KEY,dim=-1)
        result = []
        for i,(net,bands,local,glob,first_l,first_g) in enumerate(workers):
            adjusted = self.listen(i,bands,keys,values)
            final,second_l,second_g,shared,memory,temporal = net.temporal_layer(adjusted,local,glob,1)
            row = (final,torch.cat((first_l,second_l)),torch.cat((first_g,second_g)),shared)
            if return_memory:
                row = (*row,memory)
            if return_local:
                row = (*row,temporal)
            result.append(row)
        return tuple(result)


def inspect_bridge(bridge,arm):
    if (type(bridge) is not Bridge or bridge.arm!=arm or arm not in ARMS
            or sum(x.numel() for x in bridge.parameters())!=BASIS
            or any(x.dtype!=torch.float32 or not torch.isfinite(x).all() for x in bridge.parameters())):
        raise ValueError("Invalid recurrent exchange parameters")
    for i,w in enumerate(WIDTHS):
        for group,shape in ((bridge.query,(w,KEY)),(bridge.send,(w,2*KEY)),(bridge.receive,(KEY,w))):
            if (len(group)!=3 or type(group[i]) is not nn.Linear or group[i].bias is not None
                    or (group[i].in_features,group[i].out_features)!=shape):
                raise ValueError("Changed projection layout")
        for tag,t in zip(("offset","allowed"),coordinates(i,arm),strict=True):
            value = getattr(bridge,f"{tag}_{i}")
            if value.dtype!=t.dtype or not torch.equal(value.cpu(),t):
                raise ValueError("Changed coordinates or control mask")


def private(peers,start,arm):
    group = paired.private(peers,start)
    group["bridge"] = Bridge(arm).to(start.window.device)
    return group


def replay(peers,bridge,wave,truth,guard):
    """Use the exact reference chunking with a single physical stereo example."""
    if wave.size(0)!=1:
        raise ValueError("Score one physical recording at a time")
    summarize = partial(model.original,exchange=bridge)
    return core.data.cached._cache(peers,wave,truth,core.WARM,guard,summaries=summarize)[:3]


class Stages(nn.Module):
    def __init__(self,head,bridge):
        super().__init__()
        self.head,self.bridge,self.arm = head,bridge,bridge.arm

    @property
    def edges(self):
        return self.head.edges

    def initial(self,batch):
        return self.head.initial(batch)


def inspect_adapter(adapter,arm):
    if type(adapter) is not Stages or adapter.arm!=arm:
        raise ValueError("Wrong recurrent and output stages")
    inspect_bridge(adapter.bridge,arm)
    model.inspect_adapter(adapter.head,"joint")
    return geometry(arm)["live"]


def render(peers,stages,audio,states,*,export=False):
    y,after = model.render(peers,stages.head,audio,states,export=export,exchange=stages.bridge)
    last = emit_inline(y[...,-H:],audio[...,-H:],after)
    if export or audio.size(-1)==H:
        return last,after
    return torch.cat((y[...,1:1-H],last),dim=-1),after


class StreamingExchange(model.StreamingRemix):
    """Retain the original 15 state tensors and the embedded 127-sample alignment."""
    def __init__(self,peers,stages):
        stream.StreamingAdapter.__init__(self,peers,stages,inspect_adapter)
        check_inline(self)

    def forward(self,x,*states):
        return render(self.peers,self.adapter,x,states or self.initial_state(x.size(0)))


def assemble(group,arm):
    if (type(group) is not nn.ModuleDict or tuple(group)!=("head","workers","bridge")
            or sum(v.numel() for v in group.parameters())!=TOTAL
            or any(m.training for m in group.modules())
            or any(t.requires_grad or not torch.isfinite(t).all() for t in group.parameters())):
        raise ValueError("Require a complete frozen exchange and its own workers")
    peers = dict(group["workers"].items())
    stream.verify(peers)
    stages = Stages(group["head"],group["bridge"]).eval()
    inspect_adapter(stages,arm)
    return StreamingExchange(peers,stages)
