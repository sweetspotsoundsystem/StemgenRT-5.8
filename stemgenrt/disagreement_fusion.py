"""Learned blend of the existing four offline passes with released Drums held fixed."""
import numpy as np
import torch

from . import fixed_drums_protection as protection
from . import inward_protected_full_songs as full
from . import rate_shift_ensemble as ensemble
from . import reverse_context_fusion_training as direction

METHODS = {"constant": 6, "reverse_size": 12, "disagreement": 12}
BLOCK = 1024
CHUNK = 32768
BANDS = 3


def _energy(bands, pad):
    # (source, channel, frame, band) -> (source, window, band)
    x = torch.nn.functional.pad(bands, (0, 0, 0, pad)) if pad else bands
    return x.reshape(2, 2, -1, BLOCK, BANDS).square().sum((1, 3))


def reliability(dry, backward, original, method):
    """Use estimates alone. Each stereo band has a single shared weight."""
    if (dry.ndim != 2 or dry.shape[0] != 2 or dry.shape[1] < 1 or backward.dtype != torch.float64
            or backward.shape != (2, *dry.shape, BANDS) or dry.device != backward.device
            or not torch.isfinite(dry).all() or not torch.isfinite(backward).all()):
        raise ValueError("Expected stereo audio and finite Bass and Vocal correction bands")
    pad = -dry.shape[1] % BLOCK
    energy = _energy(backward, pad)
    mix = torch.nn.functional.pad(dry.double(), (0, pad)) if pad else dry.double()
    dry_power = mix.reshape(2, -1, BLOCK).square().sum((0, 2)).view(1, -1, 1)
    if method == "disagreement":
        if (original is None or original.shape != backward.shape or original.dtype != backward.dtype
                or original.device != backward.device or not torch.isfinite(original).all()):
            raise ValueError("Missing aligned original-minus-released bands")
        signal = 4. * _energy(original, pad)
    elif method == "reverse_size":
        signal = .01 * dry_power
    else:
        raise ValueError("Expected one of the two variable-gain controls")
    length = torch.full_like(dry_power, BLOCK)
    length[:, -1] = BLOCK - pad
    floor = 1.e-8 * dry_power + 2.e-12 * length
    q = signal / (signal + energy + floor)
    if not torch.isfinite(q).all() or (q < 0.).any() or (q > 1.).any():
        raise ArithmeticError("Invalid interpolation weight")
    return q


def interpolate(q, frames):
    """Use the centres of the *actual* blocks, including a short final block."""
    if (type(frames) is not int or frames <= 0 or q.shape != (2, (frames + BLOCK - 1) // BLOCK, BANDS)
            or q.dtype != torch.float64 or not torch.isfinite(q).all() or (q < 0.).any() or (q > 1.).any()):
        raise ValueError("Invalid block schedule or gain weights")
    if q.shape[1] == 1:
        return q[:, None].expand(-1, 1, frames, -1)
    starts = torch.arange(0, frames, BLOCK, device=q.device, dtype=q.dtype)
    centres = .5 * (starts + (starts + BLOCK).clamp_max(frames) - 1.)
    pos = torch.arange(frames, device=q.device, dtype=q.dtype)
    right = torch.searchsorted(centres, pos).clamp(1, len(centres) - 1)
    left = right - 1
    a = ((pos - centres[left]) / (centres[right] - centres[left])).clamp(0., 1.)
    return torch.lerp(q[:, left], q[:, right], a[None, :, None])[:, None].clamp(0., 1.)


def design(backward, q):
    if q is None:
        return backward
    weight = interpolate(q, backward.shape[2])
    return torch.cat((backward * (1. - weight), backward * weight), -1)


def features(dry, original, released, reverse, first, stop, methods):
    """Yield designs in deterministic order, sharing the two sets of band filters."""
    if (not methods or len(set(methods)) != len(methods) or not set(methods) <= set(METHODS)
            or not 0 <= first < stop <= dry.shape[-1] or dry.ndim != 2 or dry.shape[0] != 2
            or any(x.shape != (4, *dry.shape) or x.device != dry.device or x.dtype != torch.float32
                   for x in (original, released, reverse)) or dry.dtype != torch.float32):
        raise ValueError("Unknown method or unaligned four-pass input")
    backward = direction.bands(released, reverse, first, stop)[1:3]
    hint = direction.bands(released, original, first, stop)[1:3] if "disagreement" in methods else None
    for name in methods:
        q = None if name == "constant" else reliability(dry[:, first:stop], backward, hint, name)
        yield name, design(backward, q)


def estimate(dry, released, design_matrix, coefficients):
    """Blend only Bass and Vocals, reconstruct Other, then enforce the same eight bounds."""
    if (released.shape != (4, *dry.shape) or released.dtype != torch.float32
            or released.device != dry.device or dry.dtype != torch.float32 or dry.ndim != 2
            or dry.shape[0] != 2 or dry.shape[1] < 1 or coefficients.shape not in ((6,), (12,))
            or design_matrix.shape != (2, 2, dry.shape[1], coefficients.numel() // 2)
            or design_matrix.device != dry.device or coefficients.device != dry.device
            or coefficients.dtype != torch.float64 or design_matrix.dtype != torch.float64
            or not torch.isfinite(coefficients).all() or not torch.isfinite(design_matrix).all()
            or (coefficients < 0.).any() or (coefficients > .5).any()):
        raise ValueError("Invalid bounded coefficients, design or signal")
    shift = (design_matrix * coefficients.reshape(2, 1, 1, -1)).sum(-1)
    drums = released[0]
    bass, vocals = (released[1:3].double() + shift).float()
    raw = torch.stack((drums, bass, vocals, dry - ((drums + bass) + vocals)))
    return protection.protect(dry, released, raw, mode="fixed")


@torch.inference_mode()
def render_fitted(wave, separate, coefficients, *, method="disagreement", device="cuda"):
    """Apply a frozen gain vector to a complete stereo recording in bounded chunks.

    The separator callback starts with fresh state for each of the four passes.
    Include neighbouring blocks when interpolating across chunk boundaries.
    """
    if method not in METHODS or len(coefficients) != METHODS[method]:
        raise ValueError("Unknown gain vector")
    data = ensemble.checked_mix(wave)
    weights = torch.as_tensor(coefficients, dtype=torch.float64, device=device)
    if weights.ndim != 1 or not torch.isfinite(weights).all() or (weights < 0.).any() or (weights > .5).any():
        raise ValueError("Invalid endpoint")
    original, released, reverse = full.members(data, separate)
    total = data.shape[1]
    output = np.empty_like(released)
    for at in range(0, total, CHUNK):
        stop = min(total, at + CHUNK)
        first = max(0, at - BLOCK)
        last = min(total, stop + BLOCK)
        left = max(0, first - direction.fusion.HALF)
        right = min(total, last + direction.fusion.HALF)
        x, a, r, d = [torch.from_numpy(t[..., left:right]).to(device)
                      for t in (data, original, released, reverse)]
        _, design_matrix = next(features(x, a, r, d, first - left, last - left, [method]))
        part = slice(at - left, stop - left)
        subset = design_matrix[:, :, at - first:stop - first]
        y, _ = estimate(x[:, part], r[..., part], subset, weights)
        output[..., at:stop] = y.cpu().numpy()
    return output
