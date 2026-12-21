"""Causal low-frequency Bass continuation from a previously observed waveform cycle."""
from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F

HOP = 128
RATE = 44100
TAPS = 384
PITCH_HISTORY = 2048
SAFETY_GAP = 384
LAGS = tuple(range(96, 1009, 8))
HISTORY = 4096
BLEND = .35


def lowpass(x):
    pole = math.exp(-2*math.pi*230/RATE)
    taps = torch.arange(TAPS,device=x.device,dtype=torch.float64)
    impulse = (taps+1)*pole**taps
    kernel = (impulse / impulse.sum()).to(x.dtype).flip((0,)).view(1,1,-1)
    flat = x.reshape(-1,1,x.shape[-1])
    return F.conv1d(F.pad(flat,(TAPS-1,0)),kernel).reshape_as(x)


def window_sum(x, ends, length):
    """Sum samples in [end-length,end), treating the signal before time zero as silence."""
    prefix = F.pad(x.cumsum(-1,dtype=torch.float64),(1,0))
    upper = ends.clamp(0,x.shape[-1])
    lower = (ends-length).clamp(0,x.shape[-1])
    return prefix.index_select(-1,upper)-prefix.index_select(-1,lower)


def periods(low, starts):
    # Preserve the individual stereo channels in the correlations, including anti-phase bass.
    stride = 4
    past = low[..., ::stride].double()
    length = PITCH_HISTORY//stride
    ends = (starts-SAFETY_GAP)//stride
    sx = window_sum(past,ends,length)
    xx = window_sum(past.square().sum(1),ends,length)-sx.square().sum(1)/length
    samples = torch.arange(past.shape[-1],device=past.device)
    padded = F.pad(past,(LAGS[-1]//stride,0))
    scores = []
    choices=torch.tensor(LAGS,device=low.device)
    for batch in choices.split(12):
        lag = batch//stride
        indexed = samples[None]+LAGS[-1]//stride-lag[:,None]
        shifted = padded[..., indexed]
        sy = window_sum(shifted,ends,length)
        yy = window_sum(shifted.square().sum(1),ends,length)-sy.square().sum(1)/length
        xy = window_sum((past[:,:,None]*shifted).sum(1),ends,length)-(sx[:,:,None]*sy).sum(1)/length
        den = (xx[:,None].clamp_min(0)*yy.clamp_min(0)).sqrt().clamp_min(1e-12)
        scores.append((xy/den).clamp(-1,1))
    corr = torch.cat(scores,1)
    best = corr.amax(1)
    # Among nearly equal peaks choose the shortest repeating cycle.
    index = (corr >= best[:,None]-.01).to(torch.int32).argmax(1)
    return choices[index],corr.gather(1,index[:,None]).squeeze(1)


@dataclass
class CycleOutputs:
    bass: torch.Tensor
    attenuation: torch.Tensor
    gain: torch.Tensor
    lag_samples: torch.Tensor
    correlation: torch.Tensor
    state: torch.Tensor


def correct(bass, drums, state=None):
    """Process complete streaming hops using only available Bass and Drums estimates."""
    if bass.ndim!=3 or bass.shape[1]!=2 or bass.shape!=drums.shape or bass.dtype!=torch.float32 or drums.dtype!=bass.dtype:
        raise ValueError("Require equally shaped stereo float32 Bass and Drums batches")
    if bass.device!=drums.device or bass.shape[-1]==0 or bass.shape[-1]%HOP:
        raise ValueError("Require complete hops on one device")
    expected=(bass.shape[0],2,2,HISTORY)
    if state is None:state=bass.new_zeros(expected)
    if state.shape!=expected or state.dtype!=bass.dtype or state.device!=bass.device:
        raise ValueError("Invalid streaming history")
    joined=torch.cat((state,torch.stack((bass,drums),1)),dim=-1)
    low=lowpass(joined)
    lb,ld=low.unbind(1)
    starts=torch.arange(HISTORY-HOP,joined.shape[-1],HOP,device=bass.device)
    lag,rho=periods(lb,starts)

    def rms(x,ends,count):
        power=window_sum(x.double().square().mean(1),ends,count)/count
        return power.clamp_min(0).sqrt()
    prior_bass=rms(lb,starts-SAFETY_GAP,PITCH_HISTORY)
    drum_now=rms(ld,starts,HOP)
    drum_before=rms(ld,starts-512,1024)
    competition=((drum_now-1.25*drum_before)/(.5*prior_bass+.008)).clamp(0,1)
    confidence=((rho-.84)/(.96-.84)).clamp(0,1)
    gate=(BLEND*confidence*competition*(prior_bass/.012).clamp(0,1)).float()
    offsets=torch.arange(HOP,device=bass.device)
    positions=starts[1:,None]+offsets
    now=lb[...,HISTORY:].reshape(*bass.shape[:-1],-1,HOP)
    def prior(ids):
        ix=(positions[None]-ids[...,None]).flatten(1)
        return lb.gather(2,ix[:,None].expand(-1,2,-1)).reshape_as(now)
    fade=(.5-.5*torch.cos(offsets.double()*math.pi/(HOP-1))).float()
    old_weight=gate[:,:-1,None]*(1-fade)
    new_weight=gate[:,1:,None]*fade
    gain=old_weight+new_weight
    subtraction=(gain[:,None]*now).flatten(-2)
    restored=(old_weight[:,None]*prior(lag[:,:-1])+new_weight[:,None]*prior(lag[:,1:])).flatten(-2)
    next_state=joined[...,-HISTORY:].contiguous()
    return CycleOutputs(bass-subtraction+restored,bass-subtraction,gain.flatten(1),
                        lag[:,1:],rho[:,1:],next_state)
