"""Matched four-way drum and bass exchanges for a frozen stereo separator."""
import math

import numpy as np
import torch

from . import fader_null

HOP = fader_null.HOP
PREFIX = 96 * HOP
FADE = 2 * HOP
START = PREFIX + FADE + 16 * HOP
CONDITIONS = ("whole", "kick_attack", "bass_sustain")
# Cell indices denote (Bass passage, Drums passage). The fifth is an original-input sham.
CELLS = ((0, 0), (0, 1), (1, 0), (1, 1), (0, 0))
DIRECTIONS = {
    "drums_into_bass": (0, 1, ((0, 1), (2, 3))),
    "bass_into_drums": (1, 0, ((0, 2), (1, 3))),
}
FIELDS = ("changed_energy", "held_energy", "wrong_energy", "changed_error", "changed_dot")


def crossing(anchor, alternate, warm):
    mix = anchor["mixture"]
    if mix.ndim != 2 or mix.shape[0] != 2 or mix.dtype != torch.float32:
        raise ValueError("A stereo float32 mixture is required")
    if warm < HOP or warm % HOP or mix.shape[1] % HOP or mix.shape[1] <= warm + START:
        raise ValueError("Invalid warmup or insufficient hop-aligned audio")
    if any(p[s].shape != mix.shape for p in (anchor, alternate) for s in ("drums", "bass")):
        raise ValueError("The exchanged stems must have identical shapes")
    envelope = mix.new_ones(mix.shape[-1])
    onset = warm + PREFIX
    envelope[:onset] = 0
    phase = torch.arange(FADE, dtype=torch.float64, device=mix.device) * (math.pi / (FADE - 1))
    envelope[onset:onset + FADE] = (1 - phase.cos()) / 2
    dd = (alternate["drums"] - anchor["drums"]) * envelope
    db = (alternate["bass"] - anchor["bass"]) * envelope
    waves = torch.stack((mix, mix + dd, mix + db, mix + dd + db, mix))
    gain = (.95 / waves.abs().amax().clamp_min(1e-12)).clamp_max(1.)
    targets = torch.stack([
        torch.stack((anchor["drums"] + d * dd, anchor["bass"] + b * db))
        for b, d in CELLS
    ])
    return waves * gain, targets[..., warm:] * gain, float(gain)


def band_rms(wave, last_bin):
    """Reference-only RMS per hop in the selected 1024-point analysis bands."""
    arr = np.asarray(wave)
    if arr.ndim != 2 or arr.shape[0] != 2 or arr.shape[-1] % HOP:
        raise ValueError("Expected full stereo hops")
    n = arr.shape[-1] // HOP
    padded = np.pad(arr, ((0, 0), (512, 512)))
    frames = np.lib.stride_tricks.sliding_window_view(padded, 1024, axis=-1)[:, :n*HOP:HOP]
    hann = np.hanning(1024).astype(np.float32)
    coeff = np.fft.rfft(frames * hann, axis=-1)[..., 1:last_bin+1]
    power = np.square(abs(coeff), dtype=np.float64).sum(axis=-1).mean(axis=0)
    return np.sqrt(2 * power / (1024 * np.square(hann, dtype=np.float64).sum()))


def reference_masks(first, second, warm):
    """Use identical reference-defined time masks for both directions of a quartet."""
    bass = [band_rms(p["bass"], 14) for p in (first, second)]
    drums = [band_rms(p["drums"], 4) for p in (first, second)]
    if any(x.shape != bass[0].shape for x in [*bass, *drums]):
        raise ValueError("Different reference lengths")
    attack = np.zeros(bass[0].size, dtype=bool)
    for level in drums:
        rise = np.maximum(0., level[3:] - level[:-3])
        threshold = max(.002, .12 * float(rise.max(initial=0)))
        peaks = np.flatnonzero((rise[1:-1] >= rise[:-2]) & (rise[1:-1] > rise[2:]) &
                               (rise[1:-1] >= threshold)) + 4
        last = -40
        for at in peaks:
            if at - last >= 30:
                attack[at:at+21] = True
                last = at
    sustain = np.zeros_like(attack)
    for level in bass:
        # 29 hops span 84 ms. A stable note stays audible and within 6 dB over that interval.
        history = np.lib.stride_tricks.sliding_window_view(level, 29)
        low, high = history.min(axis=-1), history.max(axis=-1)
        sustain[28:] |= (low >= .004) & (high <= 2 * low)
    score = np.arange(attack.size) * HOP >= warm + START
    bass_active = np.maximum(*bass) >= .004
    selection = (score, score & attack & bass_active, score & ~attack & sustain)
    return {key: mask[warm // HOP:] for key, mask in zip(CONDITIONS, selection, strict=True)}


def statistics(output, waves, targets, warm, masks):
    """Measure both edges of each source swap and divide by their actual change energy."""
    p = output.double()
    truth = targets.double()
    mix = waves[..., warm:].double()
    sham = float((p[4] - p[0]).abs().amax())
    prefix = float((p - p[:1])[..., :PREFIX-HOP].abs().amax())
    accounting = float((p.sum(dim=1) - mix).abs().amax())
    changed_input = 0.
    held_source = 0.
    sums = {}
    for name, (changed, held, edges) in DIRECTIONS.items():
        before, after = zip(*edges, strict=True)
        original, edited = p[list(before)], p[list(after)]
        dt = truth[list(after), changed] - truth[list(before), changed]
        physical = mix[list(after)] - mix[list(before)]
        changed_input = max(changed_input, float((physical - dt).abs().amax()))
        held_source = max(held_source, float((truth[list(after), held] - truth[list(before), held]).abs().amax()))
        want = truth[list(before), held]
        response = edited[:, changed] - original[:, changed]
        wrong = edited[:, held] - original[:, held]
        sample_fields = torch.stack((dt.square(), want.square(), wrong.square(),
                                     (response - dt).square(), response * dt))
        per_hop = sample_fields.reshape(len(FIELDS), 2, 2, -1, HOP).sum(dim=(1, 2, 4))
        sums[name] = {}
        for key, mask in masks.items():
            selected = torch.as_tensor(mask, device=output.device, dtype=torch.bool)
            totals = per_hop[:, selected].sum(dim=1).tolist()
            sums[name][key] = dict(zip(FIELDS, totals, strict=True)) | {"samples": 4 * HOP * int(mask.sum())}
    controls = dict(sham=sham, prefix=prefix, mixture_closure=accounting,
                    changed_input=changed_input, held_source=held_source)
    if max(controls.values()) > 2e-6 or not all(math.isfinite(x) for x in controls.values()):
        raise ArithmeticError(f"Stem-swap physical control failed: {controls}")
    return sums, controls
