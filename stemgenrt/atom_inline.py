"""Emit a single already-determined endpoint for the learned waveform model."""
import torch

from . import atom_remix as atom
from .specialist_exchange_export import export_adapter


def emit_inline(raw,audio,after):
    """Use the saved filter, its input history and the current overlap tails.

    The new frame and new waveform basis have zero weight at index zero.
    The mid-side filters still operate on the first sample, with all their
    weight on the previous set of coefficients retained in state 14.
    """
    if (audio.ndim!=3 or audio.shape[1:]!=(2,128)
            or raw.shape!=(audio.size(0),4,2,128) or len(after)!=15
            or after[13].shape!=(audio.size(0),8,2,128)
            or after[14].shape!=(audio.size(0),1,2,3,8*atom.L)
            or any(after[j].shape!=(audio.size(0),1,2,128) for j in (3,4,8,12))):
        raise ValueError("Expected one stereo call and the 15 returned waveform states")
    wave = after[4][:,0,:,:1]
    drums,bass,vocal = (after[k][:,0,:,:1] for k in (3,8,12))
    dry = audio[...,:1]
    base = atom.stream.combine(dry,(drums+wave,bass,vocal))
    # All three differences between overlapping spectral estimates vanish
    # at zero. The waveform contribution of Drums is the saved tail.
    zero = torch.zeros_like(wave)
    now = torch.cat((base,torch.stack((wave,zero,zero,zero),1)),1)
    history = torch.cat((after[13],now),-1)
    samples = torch.stack([history[...,128-j] for j in atom.TAPS],-1)
    left,right = samples.unbind(2)
    modes = .5*torch.stack((left+right,left-right),1)
    # A four-column product preserves the matrix path of the full hop on
    # the tested CPU backend. All columns refer to the same known sample.
    taps = modes.reshape(-1,2,8*atom.L,1).expand(-1,-1,-1,4)
    change = torch.matmul(after[14][:,0],taps)[...,:1]
    mid,side = change.unbind(1)
    output = base[:,:3]+torch.stack((mid+side,mid-side),2)
    point = atom.stream.combine(dry,output.unbind(1))
    return torch.cat((raw[...,1:],point),-1)


def export_inline(model,destination):
    if type(model) is not atom.StreamingRemix or model.training:
        raise ValueError("Expected an evaluation-mode waveform model")
    atom.stream.verify(model.peers)
    if model.adapter.window[0]!=0 or model.adapter.edge[0]!=0 or min(atom.TAPS)<0 or max(atom.TAPS)>128:
        raise ValueError("First filter output still needs another call")
    for peer in model.peers.values():
        s = peer.synthesis
        if s.spectral_window[0]!=0 or s.window[0]!=0 or s.spectral_denominator[0]!=1:
            raise ValueError("First sample still needs a later contribution")

    def inspect(adapter,arm):
        spec = atom.inspect_adapter(adapter,arm)
        if (spec["rate"]!=44100 or spec["hop"]!=spec["graph_alignment"] or spec["hop"]!=128
                or spec["flush_hops"]!=1 or spec["lookahead_added_samples"]!=0
                or spec["algorithmic_latency_samples"]!=256):
            raise ValueError("Unexpected source waveform geometry")
        return spec|dict(graph_alignment=127,graph_alignment_samples=127,algorithmic_latency_samples=255,
                         embedded_inline_output=True,extra_queue_samples=0,live_input=True,
                         hop_samples=128,sample_rate=44100,acquisition_samples=128,
                         discard_initial_samples=127,host_postprocessing=False,
                         file_playback=False,added_buffer_samples=0,inline_function=None)

    def render(peers,adapter,audio,states,*,export=False):
        raw,after = atom.render(peers,adapter,audio,states,export=export)
        return emit_inline(raw,audio,after),after

    return export_adapter(model,destination,model_type=atom.StreamingRemix,inspect=inspect,
                          render=render,schema="inline-"+atom.SCHEMA)
