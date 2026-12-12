"""Overlap the four independent time origins on CUDA without changing a model batch.

One host worker uses a private CUDA stream and independent recurrent buffers
for each recording orientation. Keep the same priming hop, FFT and recurrent
block sizes, final padding, mix arithmetic, guards and residual convention.
"""
import numpy as np
import torch
from torch.nn import functional as F

from . import cuda_block_replay as replay
from . import drum_conditioned_bass as cascade
from . import inward_protected_full_songs as full
from . import parallel_residual_vocals as native
from . import rate_shift_ensemble as ensemble

BLOCK = replay.BLOCK
HOP = cascade.HOP
ORDER = ("drums","vocals","bass","donor")


class Sweep:
    """Run one original specialist and transfer its complete aligned waveform once."""
    def __init__(self, child, wave):
        if (wave.ndim!=3 or wave.shape[:2]!=(child.batch,2) or wave.size(-1)<1
                or wave.dtype!=torch.float32 or wave.device!=torch.device("cuda:0")
                or child.stream!=torch.cuda.current_stream() or child.model.training
                or not torch.is_inference_mode_enabled()):
            raise ValueError("Invalid frozen specialist input or stream")
        self.child = child
        self.wave = wave
        self.result = torch.empty_like(wave)
        self.ok = wave.new_ones((),dtype=torch.bool)
        self.next = 0
        prime = wave[..., :HOP].contiguous()
        self.state = child.model.render(F.pad(prime,(0,HOP-prime.size(-1)))).state
        child.eager += 1

    def step(self):
        model = self.child
        left = self.next
        if torch.cuda.current_stream()!=model.stream or left>=self.wave.size(-1):
            raise ValueError("No pending block on this stream")
        width = min(BLOCK,self.wave.size(-1)-left)
        n = width+(-width)%HOP
        frame = self.wave[...,left+HOP:left+HOP+n]
        if frame.size(-1)<n:
            frame = F.pad(frame,(0,n-frame.size(-1)))
        if n!=BLOCK or model.calls<2:
            prediction = model.render(frame.contiguous(),self.state)
        else:
            # The previous state must be copied before its graph buffers are reused.
            # Only the deployment waveform and current recurrent state are needed.
            model.audio.copy_(frame)
            for dest,src in zip(model.state,self.state,strict=True):
                dest.copy_(src)
            model.graph.replay()
            prediction = model.result
            model.calls += 1
        self.state = prediction.state
        right = left+width
        self.ok.logical_and_((prediction.delayed_mixture[..., :width]==self.wave[...,left:right]).all())
        self.result[...,left:right].copy_(prediction.deployed[:,0,:,:width])
        self.next = right


def check_media(waves):
    if not 1<=len(waves)<=4:
        raise ValueError("Expected at most four simultaneous origins")
    for x in waves:
        ensemble.checked_mix(x)


class Concurrent:
    """A single registered device. The four streams never share states or capture buffers."""

    def __init__(self,renderer,*,lanes=4):
        if (not torch.cuda.is_available() or torch.cuda.device_count()!=1 or
                type(lanes) is not int or lanes not in (1,2,4)):
            raise ValueError("Use one GPU with one, two or four CUDA streams")
        if renderer.schedule!="parallel" or tuple(renderer.peers)!=("drums","bass","vocals"):
            raise ValueError("Unexpected separator or residual schedule")
        self.owner = torch.cuda.current_stream()
        self.source = renderer
        self.streams = [torch.cuda.Stream() for _ in range(lanes)]
        self.models = []
        for stream in self.streams:
            stream.wait_stream(self.owner)
            with torch.cuda.stream(stream):
                local = replay.captured_renderer(renderer)
                self.models.append(dict(local.peers,donor=local.expert))

    def counters(self):
        return [{k:dict(replays=t.calls,original=t.eager,compared=t.checked) for k,t in lane.items()}
                for lane in self.models]

    def group(self,name,inputs):
        if (torch.cuda.current_stream()!=self.owner or not 1<=len(inputs)<=len(self.models)
                or name not in ORDER or not torch.is_inference_mode_enabled()):
            raise ValueError("Unexpected inference schedule or stream")
        starts = [a.contiguous().to("cuda") for a in inputs]
        streams = self.streams[:len(starts)]
        jobs = []
        # Every allocation belongs to a live stream until the owning stream joins.
        for j,(stream,a) in enumerate(zip(streams,starts,strict=True)):
            stream.wait_stream(self.owner)
            with torch.cuda.stream(stream):
                a.record_stream(stream)
                jobs.append(Sweep(self.models[j][name],a))
        for block in range(0,max(a.size(-1) for a in starts),BLOCK):
            if block%(BLOCK*16)==0:
                full.allowed(self.source.plan)
            for stream,task in zip(streams,jobs,strict=True):
                if block<task.wave.size(-1):
                    with torch.cuda.stream(stream):
                        task.step()
        for stream in streams:
            self.owner.wait_stream(stream)
        for task in jobs:
            task.result.record_stream(self.owner)
            if task.next!=task.wave.size(-1) or not bool(task.ok):
                raise ArithmeticError("A replay lost a physical input sample")
        return [job.result.cpu() for job in jobs]

    def finish(self,dry,drums,voice,first,second,extra):
        # The physical gain and early residual are identical to the five-call host.
        src = self.source
        activity = cascade.activity(dry,first,"cuda")[:,None]
        bass = first + src.plan["teacher_gain"]*(activity*(second-first))
        history = torch.zeros((len(dry),2,native.shrink.WINDOW-1),device="cuda",dtype=torch.float64)
        adjusted = torch.empty_like(voice)
        for left in range(0,dry.size(-1),cascade.BLOCK):
            sl = slice(left,left+cascade.BLOCK)
            m,v,x = (a[...,sl].to("cuda") for a in (dry,voice,extra))
            fraction,history = native.shrink.activity(m,v,history)
            corrected = native.correction(m,v,x,fraction,src.knots,refine_roundoff=True)
            adjusted[...,sl] = corrected.cpu()
            for wave in (drums,bass):
                y = wave[...,sl].to("cuda")
                native.bounds.bound_ratios(m,y,y)
            native.bounds.bound_ratios(m,v,corrected)
        y = torch.stack((drums,bass,adjusted,dry-((drums+bass)+adjusted)),1)
        return y[0].numpy()

    @torch.inference_mode()
    def render_many(self,waves):
        check_media(waves)
        if torch.cuda.current_stream()!=self.owner:
            raise ValueError("The caller must own the CUDA streams")
        if len(waves)>len(self.streams):
            return [v for i in range(0,len(waves),len(self.streams))
                    for v in self.render_many(waves[i:i+len(self.streams)])]
        full.allowed(self.source.plan)
        dry = [torch.from_numpy(np.ascontiguousarray(x))[None] for x in waves]
        drums = self.group("drums",dry)
        vocals = self.group("vocals",dry)
        two = self.group("bass",[torch.cat((m,m-d)) for m,d in zip(dry,drums,strict=True)])
        raw = [b[:1] for b in two]
        second = [b[1:] for b in two]
        early = [m-((d+b)+v) for m,d,b,v in zip(dry,drums,raw,vocals,strict=True)]
        extra = self.group("donor",early)
        del early
        return [self.finish(*signals) for signals in zip(dry,drums,vocals,raw,second,extra,strict=True)]

    def members(self,dry):
        waves = origins(dry)
        estimates = self.render_many(waves)
        return combine(dry,waves,estimates)


def origins(wave):
    x = ensemble.checked_mix(wave)
    return [x,*(np.pad(x,((0,0),(s,0))) for s in ensemble.OFFSETS),np.ascontiguousarray(x[:,::-1])]


def combine(dry,waves,estimates):
    """Let the unchanged averaging code request and check all four full renders."""
    if len(waves)!=4 or len(estimates)!=4:
        raise ValueError("Missing physical origin")
    pairs = iter(zip(waves,estimates,strict=True))
    def serve(x):
        expected,y = next(pairs)
        if not np.array_equal(x,expected):
            raise ArithmeticError("Wrong requested origin")
        return y
    result = full.members(dry,serve)
    if next(pairs,None) is not None:
        raise ArithmeticError("Unused origin")
    return result
