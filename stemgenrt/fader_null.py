"""Make a reproducible Bass-fader intervention and measure its four streaming output differences."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SOURCES = ("drums", "bass", "vocals", "other")
HOP = 128
RATE = 44100
GAIN_DB = 3.
FADE = 256


def _bands(stereo, last_bin):
    audio = np.asarray(stereo, dtype=np.float32)
    padded = np.pad(audio, ((0, 0), (512, 512)))
    frames = np.lib.stride_tricks.sliding_window_view(padded, 1024, axis=-1)[:, ::HOP]
    spectrum = np.fft.rfft(frames * np.hanning(1024).astype(np.float32), axis=-1)
    return np.sqrt(np.mean(abs(spectrum[..., 1:last_bin+1])**2, axis=0))


def _attacks(values, minimum_gap):
    candidates = np.flatnonzero((values[1:-1] >= values[:-2]) & (values[1:-1] > values[2:])) + 1
    ordered = sorted(candidates, key=lambda i: (-float(values[i]), int(i)))
    kept = []
    for index in ordered:
        if values[index] > .035 * values.max() and all(abs(index-old) >= minimum_gap for old in kept):
            kept.append(int(index))
    return sorted(kept)


def find_event(bass, drums, warm):
    """Find a Bass attack and the next onset or energy release, with an overlapping low drum transient."""
    if bass.ndim != 2 or bass.shape[0] != 2 or drums.shape != bass.shape:
        raise ValueError("Stereo Bass and Drums stems of equal length are required")
    b = _bands(bass[..., warm:], 28)
    d = _bands(drums[..., warm:], 4)
    if np.max(b) < .02 or np.max(d) < .02:
        return None
    def flux(s):
        rise = np.maximum(0, s[3:] - s[:-3]).sum(-1)
        return np.convolve(np.pad(rise,(3,0)),np.ones(3)/3,mode="same")
    bf, df = flux(b), flux(d)
    ba, da = _attacks(bf, 29), _attacks(df, 17)
    level = np.sqrt(np.sum(b*b,axis=-1))
    choices = []
    for j, onset in enumerate(ba):
        if not 80 <= onset < len(b)-190:
            continue
        start = max(0, onset-2)
        following = ba[j+1] if j+1<len(ba) else len(b)-1
        peak = float(np.max(level[start:min(following,start+50)]))
        if peak < .04 * level.max():
            continue
        releases = np.flatnonzero(level[start+24:following] < .18 * peak)
        end = start+24+int(releases[0]) if len(releases) else following
        if not 28 <= end-start <= 216:
            continue
        for kick in da:
            if onset-4 <= kick <= min(onset+35,end-1):
                score = (bf[onset]/max(bf.max(),1e-12) * df[kick]/max(df.max(),1e-12))**.5
                choices.append((float(score),start,end,kick))
    if not choices:
        return None
    score, start, end, kick = max(choices,key=lambda x:(x[0],-x[1],-x[3]))
    lo,hi = warm+start*HOP,warm+end*HOP
    drum_at = warm+kick*HOP
    bass_rms = float(np.sqrt(np.square(np.asarray(bass[...,lo:hi]),dtype=np.float64).mean()))
    drum_rms = float(np.sqrt(np.square(np.asarray(drums[...,drum_at:drum_at+1024]),dtype=np.float64).mean()))
    if bass_rms < .003 or drum_rms < .003:
        return None
    return dict(start=lo,end=hi,drum_attack=drum_at,bass_rms=bass_rms,drum_rms=drum_rms,coincident_flux=score)


def intervention(mixture, bass, event, db=GAIN_DB):
    start,end = event["start"],event["end"]
    if (not 0 <= start < end <= mixture.shape[-1] or end-start < 2*FADE
            or mixture.shape != bass.shape or mixture.dtype != torch.float32):
        raise ValueError("Invalid fader interval or source geometry")
    envelope = mixture.new_ones(end-start)
    phase = torch.arange(FADE,dtype=torch.float64,device=mixture.device) * (math.pi/(FADE-1))
    ramp = ((1-phase.cos())/2).to(mixture.dtype)
    envelope[:FADE],envelope[-FADE:] = ramp,ramp.flip((0,))
    change = torch.zeros_like(bass)
    change[...,start:end] = math.expm1(math.log(10)*db/20) * envelope * bass[...,start:end]
    edited = mixture+change
    peak = torch.maximum(mixture.abs().amax(),edited.abs().amax()).clamp_min(1e-12)
    common = (.95/peak).clamp_max(1.)
    return torch.stack((mixture*common,edited*common)),change*common,common


def peer_models(systems):
    return nn.ModuleDict(dict(zip(SOURCES[:3],systems[2:5],strict=True))).eval().requires_grad_(False)


def render(peers, waves, warm):
    """Carry each true specialist through warmup, flush once and align to the physical input."""
    estimates=[]
    for key in SOURCES[:3]:
        child=peers[key]
        with torch.no_grad():
            state=child.render(waves[...,:warm]).state
        scored=waves[...,warm:]
        out=child.render(F.pad(scored,(0,HOP)),state)
        if not torch.equal(out.delayed_mixture[...,HOP:],scored):
            raise ValueError("Fader rendering lost physical alignment")
        estimates.append(out.deployed[:,0,...,HOP:])
    drums,bass,vocals=estimates
    other=waves[...,warm:]-((drums+bass)+vocals)
    return torch.stack((*estimates,other),dim=1)


def null_statistics(output, waves, target, event, warm):
    original,edit=output[:2].double().unbind(0)
    actual=edit-original
    target=target[...,warm:].double()
    truth=torch.zeros_like(actual);truth[1]=target
    energy=lambda x:x.square().sum((-1,-2))
    power=energy(target)
    if power<=1e-10:
        raise ValueError("The reference fader move is silent")
    lo,hi=event["start"]-warm,event["end"]-warm
    prefix=actual[...,:max(0,lo-HOP)]
    eps=float((actual.sum(0)-(waves[1,:,warm:]-waves[0,:,warm:]).double()).abs().amax())
    sham=float((output[2]-output[0]).abs().amax()) if len(output)==3 else None
    if eps>2e-6 or (sham is not None and sham>2e-6) or (prefix.numel() and float(prefix.abs().amax())>2e-6):
        raise ArithmeticError("Mixture accounting, identical-input null, or causal prefix failed")
    return dict(target_energy=float(power),response_energy=energy(actual).tolist(),
                error_energy=energy(actual-truth).tolist(),bass_dot=float((actual[1]*target).sum()),
                tail_energy=energy(actual[...,hi:]).tolist(),conservation_max=eps,
                common_prefix_max=float(prefix.abs().amax()) if prefix.numel() else 0.,sham_max=sham)


def summary(rows):
    eligible=[r for r in rows if r.get("event") is not None]
    if not eligible:return None
    expected=sum(r["target_energy"] for r in eligible)
    errors=np.sum([r["error_energy"] for r in eligible],axis=0)/expected
    wrong=float(errors[[0,2,3]].sum())
    return dict(events=len(eligible),wrong_ratio=wrong,wrong_db=10*math.log10(max(wrong,1e-24)),
                per_stem_error_ratio=errors.tolist(),bass_transfer=sum(r["bass_dot"] for r in eligible)/expected)
