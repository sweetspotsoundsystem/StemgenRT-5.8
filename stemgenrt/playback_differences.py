"""Paired playback error locations and same-input processing controls.

Every tolerance uses the magnitude of the original CUDA output. This keeps
the sample selection fixed across the counterfactual comparisons.
"""
import math

import numpy as np

ABSOLUTE = 2.e-5
RELATIVE = 2.e-4
STRIDE = 32768
HOP = 128
REGION = 1024
STEMS = ("drums", "bass", "vocals", "other")
ARMS = ("original", "released", "raw", "inward")
CONTRASTS = ("actual", "input_cpu", "input_cuda", "arithmetic_host", "arithmetic_gpu")


def _same(*arrays):
    x = arrays[0]
    if (not all(isinstance(v, np.ndarray) for v in arrays)
            or x.ndim < 2 or x.shape[-2] != 2 or not x.shape[-1]
            or any(v.dtype != np.float32 or v.shape != x.shape or not np.isfinite(v).all() for v in arrays)):
        raise ValueError("Expected matching finite float32 stereo waveforms")


def _slices(n):
    return (slice(i, min(i+STRIDE, n)) for i in range(0, n, STRIDE))


def _counts(mask, width):
    padded = np.pad(mask.sum(axis=0), (0, -mask.shape[1] % width))
    return padded.reshape(-1, width).sum(1)


def stereo(host, cuda):
    """Locate the first, last and densest differences for a single stereo stem."""
    _same(host, cuda)
    if host.ndim != 2:
        raise ValueError("Supply exactly one stereo estimate")
    n = host.shape[-1]
    peak = ratio = 0.
    first = last = peak_channel = peak_at = None
    counts = np.zeros(2, dtype=np.int64)
    hops = np.zeros(math.ceil(n / HOP), dtype=np.int64)
    powers = []
    for sl in _slices(n):
        ref = cuda[:, sl].astype(np.float64)
        delta = np.abs(host[:, sl].astype(np.float64) - ref)
        fence = ABSOLUTE + RELATIVE * np.abs(ref)
        outside = delta > fence
        counts += outside.sum(axis=1)
        local = _counts(outside, HOP)
        offset = sl.start // HOP
        hops[offset:offset+len(local)] = local
        bad = np.flatnonzero(np.any(outside, axis=0))
        if bad.size:
            if first is None:
                first = sl.start + int(bad[0])
            last = sl.start + int(bad[-1])
        maximum = float(delta.max())
        if maximum > peak:
            peak = maximum
            c, t = np.unravel_index(delta.argmax(), delta.shape)
            peak_at, peak_channel = sl.start + int(t), int(c)
        ratio = max(ratio, float(np.max(delta / fence)))
        powers.append(float(np.sum(delta * delta)))
    affected = np.flatnonzero(hops)
    block_counts = np.add.reduceat(hops, np.arange(0, len(hops), REGION // HOP))
    order = sorted(np.flatnonzero(block_counts), key=lambda x: (-block_counts[x], x))
    groups = int(np.count_nonzero(np.diff(affected) > 1)) + int(bool(affected.size))
    return dict(frames=n, samples=host.size, peak=peak, peak_frame=peak_at, peak_channel=peak_channel,
                ratio=ratio, rms=math.sqrt(math.fsum(powers)/host.size), outside=int(counts.sum()),
                channels=counts.tolist(), first=first, last=last, hops=len(affected), hop_runs=groups,
                blocks=len(order), dense=[[int(i), int(block_counts[i])] for i in order[:16]])


def stems(host, cuda):
    """Separate disagreements in the output channels from the physical input condition."""
    _same(host, cuda)
    if host.ndim != 3 or host.shape[0] != 4:
        raise ValueError("Expected four stereo estimates")
    values = {k: stereo(a,b) for k,a,b in zip(STEMS,host,cuda,strict=True)}
    return dict(samples=host.size, peak=max(v["peak"] for v in values.values()),
                outside=sum(v["outside"] for v in values.values()), stems=values)


def crossover(host_cpu, host_cuda, gpu_cpu, gpu_cuda):
    """Cross playback inputs with arithmetic backends and preserve a common denominator.

    The first word names the origin of the upstream signals, the second
    describes where the same postprocessing was executed. The actual
    comparison is the native pair against the original CUDA pair.
    """
    _same(host_cpu, host_cuda, gpu_cpu, gpu_cuda)
    results = {k:dict(samples=gpu_cuda.size, outside=0, retained=0, added=0, peak=0., squared=0.)
               for k in CONTRASTS}
    for sl in _slices(gpu_cuda.shape[-1]):
        hh, hg, gh, gg = [w[..., sl].astype(np.float64) for w in (host_cpu, host_cuda, gpu_cpu, gpu_cuda)]
        fence = ABSOLUTE + RELATIVE * np.abs(gg)
        bad = np.abs(hh - gg) > fence
        for key, a, b in (("actual", hh, gg), ("input_cpu", hh, gh), ("input_cuda", hg, gg),
                          ("arithmetic_host", hh, hg), ("arithmetic_gpu", gh, gg)):
            delta = np.abs(a - b)
            hit = delta > fence
            entry = results[key]
            entry["peak"] = max(entry["peak"], float(np.max(delta)))
            entry["outside"] += int(hit.sum())
            entry["retained"] += int((bad & hit).sum())
            entry["added"] += int((hit & ~bad).sum())
            entry["squared"] += float(np.sum(delta * delta))
    for item in results.values():
        item["rms"] = math.sqrt(item.pop("squared") / item["samples"])
    return results


def select_regions(host, cuda, limit=16):
    """Return nonempty 1,024-frame regions, ranked by error count then start."""
    _same(host, cuda)
    if host.ndim not in (2,3) or type(limit) is not int or not 1 <= limit <= 64:
        raise ValueError("A bounded count of stereo regions is required")
    values = []
    for sl in _slices(host.shape[-1]):
        reference = cuda[..., sl].astype(np.float64)
        delta = np.abs(host[..., sl].astype(np.float64) - reference)
        mask = (delta > ABSOLUTE + RELATIVE * np.abs(reference)).reshape(-1, reference.shape[-1])
        counts = _counts(mask, REGION)
        values.extend((sl.start + i*REGION, int(c)) for i,c in enumerate(counts) if c)
    return sorted(values, key=lambda x:(-x[1],x[0]))[:limit]


def window_set(waves, indices):
    """Copy the specified regions, padding only a final partial block with zeros."""
    if not waves or not indices:
        raise ValueError("No paired regions selected")
    n = next(iter(waves.values())).shape[-1]
    if (len(indices) > 64 or len(set(indices)) != len(indices)
            or any(type(i) is not int or i%REGION or not 0 <= i < n for i in indices)):
        raise ValueError("Invalid region list")
    result = {}
    for name, x in waves.items():
        _same(x)
        if x.shape[-1] != n:
            raise ValueError("Different time grids")
        out = np.zeros((len(indices), *x.shape[:-1], REGION), np.float32)
        for i,start in enumerate(indices):
            count = min(REGION, n-start)
            out[i,...,:count] = x[...,start:start+count]
        result[name] = out
    return result
