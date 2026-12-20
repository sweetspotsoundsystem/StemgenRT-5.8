"""Compare two frozen predictions of the combined Drums and Bass waveform.

No guide here sees target stems. Use the reference subtraction separately as a
diagnostic only. A hop means 128 consecutive stereo samples on the dry input grid.
"""
import math

import torch
from torch.nn import functional as F

SR = 44100
HOP = 128
POLE = math.exp(-2.0 * math.pi * 250 / SR)
CONTROLS = ("sum", "level", "shape", "clip", "smooth", "average", "full")


def pack(mix, drums, bass, voice):
    return torch.stack((drums, bass, voice, mix - ((drums + bass) + voice)), dim=1)


def hops(x):
    return F.pad(x, (0, -x.size(-1) % HOP)).unflatten(-1, (-1, HOP))


def hop_energy(x):
    return hops(x).double().square().sum((-3, -1))


def match_level(wave, guide, *, per_hop):
    """Keep stereo direction unchanged. A silent original stays silent."""
    if per_hop:
        source, target = hop_energy(wave), hop_energy(guide)
    else:
        source, target = (v.double().square().sum((-2, -1), keepdim=False)[:, None]
                          for v in (wave, guide))
    gain = torch.where(source > 0, (target / source.clamp_min(1e-100)).sqrt(), 0.)
    if per_hop:
        gain = gain.repeat_interleave(HOP, -1)[..., :wave.size(-1)]
    return (wave.double() * gain[:, None]).to(wave.dtype)


def smooth_weights(stems):
    power = hop_energy(stems)
    total = power.sum(1, keepdim=True)
    weights = ((power[:, :2] * power[:, 3:4]).sqrt() / total.clamp_min(1e-100))
    prev = torch.cat((weights[..., :1], weights[..., :-1]), dim=-1)
    ramp = 0.5 - 0.5 * torch.cos(torch.arange(1, HOP + 1, device=stems.device, dtype=torch.float64)
                                 * (math.pi / HOP))
    result = prev[..., None] + (weights - prev)[..., None] * ramp
    return result.flatten(-2)[..., :stems.size(-1)].to(stems.dtype).unsqueeze(2)


def lowpass(change):
    """Zero initial state, unity DC gain. Prefix form of the 250 Hz pole.

    Each 128-sample block uses its own scan to keep powers well conditioned.
    Carry the last value between blocks. Beyond 10 preceding blocks the
    maximum omitted response to unit input is below 2e-20.
    """
    x = hops(change).double()
    power = POLE ** torch.arange(HOP, device=change.device, dtype=torch.float64)
    current = (1. - POLE) * power * (x / power).cumsum(-1)
    terminal = current[..., -1]
    history = torch.zeros_like(terminal)
    for lag in range(1, min(11, terminal.size(-1))):
        history = history + F.pad(terminal[..., :-lag], (lag, 0)) * (POLE ** (HOP * (lag - 1)))
    out = current + history[..., None] * (POLE * power)
    return out.flatten(-2)[..., :change.size(-1)].to(change.dtype)


def correct(mix, stems, delta, weights, *, filtered=True):
    d, b, v, _ = stems.unbind(1)
    drum, bass = (weights * delta.unsqueeze(1)).unbind(1)
    return pack(mix, d - drum, b - (lowpass(bass) if filtered else bass), v)


def predictions(mix, stems, joint):
    """Yield one independent correction at a time to bound peak memory."""
    if (mix.ndim != 3 or mix.shape[1] != 2 or mix.shape[-1] < 1
            or joint.shape != stems.shape or stems.shape != (len(mix), 4, 2, mix.size(-1))
            or any(t.device != mix.device or t.dtype != torch.float32 for t in (mix, stems, joint))):
        raise ValueError("Use coincident float32 stereo signals and four ordered source estimates")
    own = stems[:, 0] + stems[:, 1]
    peer = joint[:, 0] + joint[:, 1]
    w = smooth_weights(stems)
    yield "sum", correct(mix, stems, own - peer, w)
    yield "level", correct(mix, stems, own - match_level(own, peer, per_hop=True), w)
    yield "shape", correct(mix, stems, own - match_level(peer, own, per_hop=True), w)
    yield "clip", correct(mix, stems, own - match_level(own, peer, per_hop=False), w)
    yield "smooth", correct(mix, stems, own - peer, w, filtered=False)
    d, b, v = ((stems[:, :3] + joint[:, :3]) * 0.5).unbind(1)
    yield "average", pack(mix, d, b, stems[:, 2])
    yield "full", pack(mix, d, b, v)
