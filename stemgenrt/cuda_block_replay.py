"""Single-stream CUDA graph replay of an unmodified frozen specialist.

Prime, short and final nonstandard blocks still run through the original
implementation. The caller owns each returned output and recurrent state.
"""
from copy import copy
from dataclasses import fields

import torch

BLOCK = 32768


def same_tuple(example,values):
    """Rebuild the exact tuple class returned by the specialist."""
    return tuple(values) if type(example) is tuple else type(example)(*values)


def owning_output(value):
    contents = {}
    for item in fields(value):
        v = getattr(value,item.name)
        if item.name=="state":
            contents[item.name] = same_tuple(v,[t.clone() for t in v])
        else:
            contents[item.name] = v.clone() if isinstance(v,torch.Tensor) else v
    return type(value)(**contents)


def identical(a,b):
    return (a.shape==b.shape and a.device==b.device and a.dtype==b.dtype
            and torch.equal(a.contiguous().reshape(-1).view(torch.uint8),
                            b.contiguous().reshape(-1).view(torch.uint8)))


def compare(eager, replay):
    if type(eager)!=type(replay) or type(eager.state)!=type(replay.state):
        raise ArithmeticError("Changed output or state class")
    for item in fields(eager):
        a,b = getattr(eager,item.name),getattr(replay,item.name)
        if item.name=="state":
            if any(not identical(x,y) for x,y in zip(a,b,strict=True)):
                raise ArithmeticError("Graph replay changed recurrent state")
        elif isinstance(a,torch.Tensor):
            if not identical(a,b):
                raise ArithmeticError("Graph replay changed "+item.name)
        elif a!=b:
            raise ArithmeticError("Changed output metadata")


class CapturedChild:
    """One immutable network and shape, on one owning CUDA stream, for inference only."""
    def __init__(self,model,batch):
        self.model = model
        if model.training or type(batch) is not int or batch<1:
            raise ValueError("Require a frozen model and positive fixed batch")
        if (not torch.cuda.is_available() or torch.cuda.device_count()!=1 or
                any(t.requires_grad or t.device!=torch.device("cuda:0") for t in model.parameters()) or
                any(t.device!=torch.device("cuda:0") for t in model.buffers())):
            raise RuntimeError("Frozen replay needs a single CUDA device")
        self.stream = torch.cuda.current_stream()
        self.batch = batch
        self.graph = None
        self.calls = self.eager = self.checked = 0

    def capture(self, audio, state):
        if self.graph is not None:
            raise RuntimeError("Capture may only run once")
        self.audio = audio.contiguous().clone()
        self.state = same_tuple(state,[z.contiguous().clone() for z in state])
        self.side = torch.cuda.Stream()
        self.side.wait_stream(self.stream)
        with torch.cuda.stream(self.side):
            for _ in range(3):
                self.model.render(self.audio,self.state)
        self.stream.wait_stream(self.side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=self.side):
            self.result = self.model.render(self.audio,self.state)
        self.stream.wait_stream(self.side)

    @torch.inference_mode()
    def render(self,audio,state=None,*,return_memory=False):
        if (torch.cuda.current_stream()!=self.stream or self.model.training or audio.requires_grad
                or audio.device!=torch.device("cuda:0") or audio.dtype!=torch.float32):
            raise ValueError("Use the owning stream and frozen CUDA float32 inputs")
        if return_memory or state is None or audio.shape!=(self.batch,2,BLOCK):
            self.eager += 1
            return self.model.render(audio,state,return_memory=return_memory)
        if self.graph is None:
            self.capture(audio,state)
        if (type(state)!=type(self.state) or len(state)!=len(self.state) or
                any(x.shape!=y.shape or x.device!=y.device or x.dtype!=y.dtype or x.requires_grad
                    for x,y in zip(state,self.state,strict=True))):
            raise ValueError("Incorrect captured input state")
        self.audio.copy_(audio)
        for static,value in zip(self.state,state,strict=True):
            static.copy_(value)
        self.graph.replay()
        output = owning_output(self.result)
        self.calls += 1
        if self.calls<=2:
            compare(self.model.render(audio,state),output)
            self.checked += 1
        return output


def captured_renderer(source):
    """Return a separate renderer. Keep the original weights, scheduling code and input block shape."""
    if tuple(source.peers)!=("drums","bass","vocals") or source.schedule!="parallel":
        raise ValueError("Expected the frozen parallel five-call system")
    result = copy(source)
    result.peers = {k:CapturedChild(m,2 if k=="bass" else 1) for k,m in source.peers.items()}
    result.expert = CapturedChild(source.expert,1)
    return result


def counters(renderer):
    nets = dict(renderer.peers,donor=renderer.expert)
    return {k:dict(replays=m.calls,original=m.eager,compared=m.checked) for k,m in nets.items()}
