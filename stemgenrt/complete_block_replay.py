"""Evaluate the unchanged source errors, guards and residuals in fewer host round trips."""
from contextlib import contextmanager

import numpy as np
import torch

from . import full_song_replay as baseline
from . import vocal_postprocessing_replay as voice

full = baseline.full
masks = baseline.masks
BLOCK = full.BLOCK
ARMS = full.ARMS
KEY = "four_postprocessing"
PROOFS = ("certificate", "legacy_certificate")


def inputs(dry, single, released, reverse, refs, weights, at):
    """Keep the reference FFT sizes, centering, outside padding and physical targets."""
    end = min(dry.shape[1], at + BLOCK)
    left = max(0, at - full.fusion.HALF)
    right = min(dry.shape[1], end + full.fusion.HALF)
    first, last = at - left, end - left
    base = torch.from_numpy(released[..., left:right]).cuda()
    mix = torch.from_numpy(dry[..., left:right]).cuda()
    extra = torch.from_numpy(reverse[..., left:right]).cuda()
    bands = full.direction.bands(base, extra, first, last)
    raw = full.direction.estimate(mix, base, bands, weights, first, last)
    x = mix[..., first:last].contiguous()
    parent = base[..., first:last].contiguous()
    original = torch.from_numpy(single[..., at:end]).cuda()
    truth = torch.stack([torch.zeros_like(x, dtype=torch.float64) if ref is None
                         else ref[:, at:end].to("cuda", torch.float64) for ref in refs])
    return x, parent, raw, original, truth


def reduce_block(x, truth, waves, counts):
    """One reduction per stem and block. Add block totals in chronological order."""
    power = truth.square().sum((-1, -2))
    mix = x.double().square().sum().reshape(1)
    errors, valid = [], []
    for y in waves:
        valid.extend((torch.isfinite(y).all(), (y[3] == x - ((y[0] + y[1]) + y[2])).all()))
        errors.append((truth - y.double()).square().sum((-1, -2)))
    violations = (~torch.stack(valid)).sum().reshape(1)
    status = torch.cat((counts.flatten(), violations))
    return torch.stack(waves), torch.cat((mix, power, *errors)), status


def paired(x, parent, raw, original, truth):
    """Run both projections, all five accumulation paths and eleven checks without scalar reads."""
    if x.size(-1) != BLOCK or BLOCK != masks.FRAMES:
        raise ValueError("The graph is only for complete blocks")
    inward, legacy, counts = masks.guarded_outputs(*(masks.reframe(t) for t in (x, parent, raw)))
    values = (original, parent, raw, masks.natural(legacy), masks.natural(inward))
    return reduce_block(x, truth, values, counts)


def eager(x, parent, raw, original, truth):
    inward, legacy, proof = masks.eager_pair(x, parent, raw)
    counts = torch.tensor([[proof[k]["changed_blocks"], proof[k]["violations"]]
                           for k in PROOFS], dtype=torch.int64, device=x.device)
    return reduce_block(x, truth, (original, parent, raw, legacy, inward), counts)


def summarize(frames, values, counts, hashes):
    if (len(values) != 25 or len(counts) != 5 or frames < 1
            or any(counts[k] != 0 for k in (1, 3, 4))
            or not np.all(np.isfinite(values)) or min(values) < 0):
        raise ArithmeticError("Invalid residuals, source bounds or errors")
    n = (frames + masks.source.BLOCK - 1) // masks.source.BLOCK
    certificates = {}
    for i, key in enumerate(PROOFS):
        changed = counts[2*i]
        if not 0 <= changed <= n:
            raise ArithmeticError("Invalid changed-block count")
        certificates[key] = dict(blocks=n, changed_blocks=changed, source_inequalities=8*n, violations=0)
    return dict(frames=frames, mix_energy=values[0], target_energy=values[1:5],
                errors={k: values[5+4*i:9+4*i] for i, k in enumerate(ARMS)},
                hashes={k: [[h.hexdigest() for h in stem] for stem in arm] for k, arm in hashes.items()},
                exact_residual=True, **certificates)


def update(hashes, samples):
    for key, wave in zip(ARMS, samples, strict=True):
        for channels, stem in zip(hashes[key], wave, strict=True):
            for h, channel in zip(channels, stem, strict=True):
                h.update(np.ascontiguousarray(channel))


class Engine(baseline.Engine):
    """Share the approved four origin streams. Compare both schedules on the same owner."""

    def __init__(self, renderer):
        if ARMS != ("original", "released", "raw", "legacy", "inward"):
            raise ValueError("Changed stem system order")
        super().__init__(renderer, "four")
        self.multi = voice.Origins(renderer)
        self.last = voice.Replay(paired)
        self.partial_last = 0

    def choose(self, key):
        if key not in ("four", KEY):
            raise ValueError("Unknown postprocessing method")
        self.key = key
        self.multi.enabled = key == KEY

    @contextmanager
    def original(self):
        """Native verification repeats the original physical treatment on every recording."""
        before = self.key
        self.choose("four")
        try:
            yield self
        finally:
            self.choose(before)

    def post_counts(self):
        return dict(voice=self.multi.voice.calls, voice_checked=self.multi.voice.checked,
                    voice_tail=self.multi.partial_voice, measurements=self.last.calls,
                    measurements_checked=self.last.checked, measurement_tail=self.partial_last)

    @torch.inference_mode()
    def measure(self, wave, refs, weights, *, expected=None):
        if self.key == "four":
            return super().measure(wave, refs, weights, expected=expected)
        full.allowed(self.source.plan)
        dry = baseline.ensemble.checked_mix(wave.numpy())
        members = self.members(dry)
        if expected is not None:
            baseline.check_baselines(members[0], members[1], expected)
        stats = torch.zeros(25, dtype=torch.float64, device="cuda")
        checks = torch.zeros(5, dtype=torch.int64, device="cuda")
        hashes = full.audio_digest()
        for at in range(0, dry.shape[-1], BLOCK):
            if at % (16 * BLOCK) == 0:
                full.allowed(self.source.plan)
            args = inputs(dry, *members, refs, weights, at)
            if args[0].size(-1) == BLOCK:
                record = self.last(*args)
                if self.last.calls <= 2:
                    reference = eager(*args)
                    if not all(baseline.graphs.identical(a, b) for a, b in zip(record, reference, strict=True)):
                        raise ArithmeticError("Block waveform, error term or guard did not match")
                    self.last.checked += 1
            else:
                record = eager(*args)
                self.partial_last += 1
            audio, differences, counts = record
            stats += differences
            checks += counts
            update(hashes, audio.cpu().numpy())
        return summarize(dry.shape[-1], stats.tolist(), checks.tolist(), hashes)
