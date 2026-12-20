"""Isolate the signal paths in a sub-hop origin ensemble on the physical output grid."""
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from . import drum_conditioned_bass as standard
from ._model.dsp import overlap_frames
from .rate_shift_ensemble import OFFSETS
from .rhythm_frozen import BLOCK
from .rhythm_measurements import ROLES
from .rhythm_sum import pack, HOP

NFFT = 1024
WIDTH = 2 * HOP
FADE = 16
LIVE = ("base", "duplicate", "limited", "taper", "spectral", "mask", "carrier", "recrop")
OFFLINE = ("origin43", "origin85", "full", "late")
ARMS = LIVE + OFFLINE
CHEAP = ("carrier", "recrop")


def weights(x, shift, tapered):
    """Available if the shifted output of a physical sample is in the same emitted hop."""
    if shift not in OFFSETS:
        raise ValueError("Unknown offset")
    phase = torch.arange(x.size(-1), device=x.device) % HOP
    if not tapered:
        return (phase < HOP-shift).double()
    distance = torch.minimum(phase, HOP-shift-1-phase).clamp(0, FADE)
    return .5 - .5*torch.cos(torch.pi*distance.double()/FADE)


def align(y, shift, size):
    """Account for the priming hop and leading input zeros. Pad only the unused suffix."""
    cut = y[..., HOP+shift:HOP+shift+size]
    missing = size-cut.size(-1)
    if not 0 <= missing <= shift:
        raise ValueError("Incomplete frame grid")
    return F.pad(cut, (0, missing)) if missing else cut


def blocks(frames):
    """Keep FFT batches aligned with the priming hop and actual render blocks."""
    yield frames[..., :1, :]
    yield from frames[..., 1:, :].split(BLOCK // HOP, dim=-2)


def spectrum(audio, window):
    frames = F.pad(audio, (NFFT-HOP, 0)).unfold(-1, NFFT, HOP)
    return torch.cat([torch.fft.rfft(part * window) for part in blocks(frames)], -2)


def inverse(mask, carrier):
    """Preserve call granularity and the singleton source axis of the deployed decoder."""
    pieces = []
    for chunk, stft in zip(blocks(mask), blocks(carrier), strict=True):
        y = stft.contiguous()[:, None] * chunk.contiguous()[:, None]
        pieces.append(torch.fft.irfft(y, n=NFFT)[:, 0])
    return torch.cat(pieces, -2)


def synthesize(frames, layer, shift=0):
    """Reweight the same inverse transform at an earlier 256-sample synthesis crop."""
    if not 0 <= shift < HOP or frames.size(-1) != NFFT:
        raise ValueError("Invalid synthesis grid")
    start = NFFT-WIDTH-shift
    crop = frames[..., start:start+WIDTH]
    if shift:
        analysis = layer.analysis_window[start:start+WIDTH]
        window = layer.synthesis.window / analysis
        product = window * analysis
        den = product[:HOP] + product[HOP:]
    else:
        window = layer.synthesis.spectral_window
        den = layer.synthesis.spectral_denominator
    initial = crop.new_zeros(*crop.shape[:-2], HOP)
    out, _ = overlap_frames(crop*window, initial)
    return out / den.repeat(frames.shape[-2])


@dataclass
class Trace:
    audio: torch.Tensor
    mask: torch.Tensor
    carrier: torch.Tensor
    frames: torch.Tensor
    total: torch.Tensor
    spectral: torch.Tensor
    waveform: torch.Tensor
    max_error: float


def inspect_grid(layer, mix, shift):
    """Capture deployed outputs and actual masks, including the first priming frame."""
    size = mix.size(-1)
    if (size == 0 or size % HOP or mix.ndim != 3 or mix.shape[:2] != (1, 2)
            or mix.dtype != torch.float32 or shift not in (0, *OFFSETS) or layer.training):
        raise ValueError("Use one complete stereo float32 recording and a frozen separator")
    audio = F.pad(mix, (shift, (-shift) % HOP + HOP))
    collected = []

    def record(module, args, result):
        mask = torch.view_as_complex(result[0].contiguous()).permute(0, 2, 3, 1, 4)
        if mask.size(1) != 1:
            raise ValueError("Expected a single specialist")
        collected.append(mask[:, 0])

    hook = layer.backbone.register_forward_hook(record)
    parts = []
    state = None
    try:
        for x in (audio[..., :HOP], *audio[..., HOP:].split(BLOCK, dim=-1)):
            y = layer.render(x, state)
            state = y.state
            parts.append((y.deployed[:, 0], y.spectral[:, 0], y.waveform[:, 0], y.delayed_mixture))
    finally:
        hook.remove()
    raw, spec, wave, dry = (torch.cat(seq, -1) for seq in zip(*parts, strict=True))
    if (len(collected) != len(parts) or not torch.equal(align(dry, shift, size), mix)
            or not torch.equal(raw, spec + wave)):
        raise ArithmeticError("Mask collection or signal alignment changed")
    mask = torch.cat(collected, -2)
    stft = spectrum(audio, layer.analysis_window)
    if mask.shape != stft.shape:
        raise ArithmeticError("Mask and carrier grids disagree")
    frames = inverse(mask, stft)
    actual = synthesize(frames, layer)
    error = (actual-spec).abs().max().item()
    if not torch.allclose(actual, spec, atol=2.e-6, rtol=2.e-5):
        raise ArithmeticError(f"Spectral reconstruction mismatch {error}")
    return Trace(audio, mask, stft, frames, *(align(v, shift, size) for v in (raw, spec, wave)), error)


def reuse(layer, primary):
    """Generate both alternatives directly, without seeing any other mask or GRU state."""
    size = primary.total.size(-1)
    result = {k:primary.total.double().clone() for k in CHEAP}
    for shift in OFFSETS:
        fade = weights(primary.total, shift, True)
        earlier_audio = F.pad(primary.audio[..., :-shift], (shift, 0))
        carrier = spectrum(earlier_audio, layer.analysis_window)
        earlier = inverse(primary.mask, carrier)
        for key, frames, crop in (("carrier", earlier, 0), ("recrop", primary.frames, shift)):
            aligned = align(synthesize(frames, layer, crop), shift, size)
            result[key] += .25*fade*(aligned.double()-primary.spectral.double())
    return {k:v.float() for k,v in result.items()}


def alternatives(layer, mix):
    """All candidate inputs are mixture estimates. Only the two cheap arms reuse the base GRU."""
    primary = inspect_grid(layer, mix, 0)
    n, size = primary.mask.size(-2), mix.size(-1)
    native = standard.stream(layer, mix, mix.device, block=BLOCK).to(mix.device)
    if not torch.equal(primary.total, native):
        raise ArithmeticError("The unshifted duplicate must match the original renderer exactly")
    base = primary.total.double()
    result = {k:base.clone() for k in ("full", "late", *LIVE[2:])}
    reconstruction = [primary.max_error]
    for shift in OFFSETS:
        view = inspect_grid(layer, mix, shift)
        reconstruction.append(view.max_error)
        result[f"origin{shift}"] = view.total
        usable = weights(mix, shift, False)
        fade = weights(mix, shift, True)
        change = .25 * (view.total.double()-base)
        result["full"] += change
        result["limited"] += usable * change
        result["late"] += (1.-usable) * change
        result["taper"] += fade * change
        result["spectral"] += .25*fade*(view.spectral.double()-primary.spectral.double())

        # Reuse the new masks on the ordinary STFT, a diagnostic requiring extra GRU passes.
        masked = inverse(view.mask[..., :n, :], primary.carrier)
        unshifted = align(synthesize(masked, layer), 0, size)
        result["mask"] += .25*(unshifted.double()-primary.spectral.double())

    result.update(reuse(layer, primary))
    result.update(base=primary.total, duplicate=native)
    return {k:result[k].float() for k in ARMS}, reconstruction


@torch.inference_mode()
def render(peers, mix):
    if not mix.is_cuda or not torch.isfinite(mix).all():
        raise ValueError("Use finite CUDA audio")
    predictions, errors = zip(*(alternatives(peers[k], mix) for k in ROLES[:3]), strict=True)
    audio = {arm:pack(mix, *(p[arm] for p in predictions)) for arm in ARMS}
    for k, y in audio.items():
        if not torch.isfinite(y).all() or not torch.equal(y[:, 3], mix-((y[:, 0]+y[:, 1])+y[:, 2])):
            raise ArithmeticError(f"{k} is inconsistent")
    return audio, dict(zip(ROLES[:3], errors, strict=True))


def verify_deadline(peers, mix, audio, end):
    """Change all unreceived samples. Require bit identity on every emitted live hop."""
    if end % HOP or not 2*HOP <= end < mix.size(-1)-HOP:
        raise ValueError("Choose a complete interior input hop")
    altered = mix.clone()
    altered[..., end:] = .01 - mix[..., end:]
    changed, _ = render(peers, altered)
    emitted = slice(None, end-HOP)
    changed_keys = {k:float((changed[k][..., emitted]-audio[k][..., emitted]).abs().max()) for k in ARMS}
    if any(changed_keys[k] != 0 for k in LIVE):
        raise ArithmeticError("Future audio affected an already emitted sample")
    if changed_keys["full"] == 0 or changed_keys["late"] == 0:
        raise ArithmeticError("Perturbation did not trigger the offline control")
    return changed_keys
