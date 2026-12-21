"""Paired estimates for the fixed commercial and studio reference panels.

Supply corresponding squared errors in Drums, Bass, Vocals, Other order.
A positive dB change means lower error on the candidate. Reference audio
and the alignment must be identical in a pair. These functions perform no
training, gain adjustment, time search or model selection.
"""
from collections import Counter
import math

import numpy as np

from .fullsong import SOURCES


def _energies(rows, count):
    x = np.asarray(rows, dtype=np.float64)
    if x.shape != (count, 4) or not np.isfinite(x).all() or np.any(x < 0):
        raise ValueError("Expected four nonnegative finite energies per observation")
    return x


def _db(a, b):
    if np.any(a <= 0) or np.any(b <= 0):
        raise ValueError("The pooled comparison requires positive totals")
    return 10 * np.log10(a / b)


def _interval(x):
    return np.quantile(x, [.025, .975], method="linear").tolist()


def _pooled(x, y):
    return dict(db=float(_db(x.sum(), y.sum())), by_stem=_db(x.sum(0), y.sum(0)).tolist(),
                gain_pct=float(100 * (1 - y.sum() / x.sum())))


def artists(control, candidate, groups):
    """One clip per artist. Use 50,000 paired draws within two vocal activity groups."""
    x, y = (_energies(a, 48) for a in (control, candidate))
    groups = np.asarray(groups)
    if groups.shape != (48,) or Counter(groups) != {"low": 24, "mid": 24}:
        raise ValueError("Expected 24 artists per vocal activity group")
    a, b = x.sum(axis=1), y.sum(axis=1)
    change = _db(a, b)
    rng = np.random.default_rng(20261220)
    strata, draws = {}, []
    for group in ("low", "mid"):
        ids = np.flatnonzero(groups == group)
        draws.append(rng.choice(ids, size=(50000, 24), replace=True))
        strata[group] = dict(count=len(ids), delta=float(change[ids].mean()),
                             wins=int((change[ids] > 0).sum()))
    samples = np.concatenate(draws, axis=1)
    pooled = _pooled(x, y)
    omit = (change.sum() - change) / 47
    return dict(n=48, mean=float(change.mean()), median=float(np.median(change)),
                wins=int((change > 0).sum()), ties=int((change == 0).sum()),
                interval=_interval(change[samples].mean(axis=1)), strata=strata,
                pooled=pooled["db"], by_stem_pooled_db=pooled["by_stem"],
                decrease_percent=pooled["gain_pct"], omit=[float(omit.min()), float(omit.max())],
                pooled_interval=_interval(_db(a[samples].sum(axis=1), b[samples].sum(axis=1))))


def continuous(reference, control, candidate, phases, four_active):
    """One uninterrupted 720-second stereo stream. Each row covers a complete second."""
    power, x, y = (_energies(a, 720) for a in (reference, control, candidate))
    phases, four_active = np.asarray(phases), np.asarray(four_active)
    counts = {"ordinary": 632, "fade": 40, "cut": 12, "settle": 36}
    if phases.shape != (720,) or Counter(phases) != counts:
        raise ValueError("Unexpected transition coverage")
    if four_active.shape != (720,) or four_active.dtype != np.bool_:
        raise ValueError("Supply the reference activity flag for every second")
    regions = {"all": np.ones(720, dtype=bool), **{k: phases == k for k in counts}}
    regions["dense"] = regions["ordinary"] & four_active
    results = {}
    for key, mask in regions.items():
        total = power[mask].sum()
        scores = [float(_db(total, e[mask].sum())) for e in (x, y)]
        results[key] = dict(n=int(mask.sum()), sdr=scores, **_pooled(x[mask], y[mask]))
    a, b = (t.reshape(12, 60, 4).sum((1, 2)) for t in (x, y))
    omit = np.asarray([_db(np.delete(a, i).sum(), np.delete(b, i).sum()) for i in range(12)])
    return dict(phases=results, wins=int((a > b).sum()),
                leave_one_out_db=[float(omit.min()), float(omit.max())],
                median_minute_db=float(np.median(_db(a, b))))


def _score_vectors(record):
    scores = record["scores"]
    vectors = []
    for name in SOURCES:
        frames = np.array([np.nan if f is None else float(f)
                           for f in scores["museval"]["SDR"][name]])
        if frames.ndim != 1 or len(frames) != record["frames"] // 44100:
            raise ValueError("Incomplete museval frame coverage")
        defined = frames[~np.isnan(frames)]
        median = np.median(defined) if defined.size else np.nan
        signal, error = (float(scores[key][name]) for key in ("reference_energy", "error_energy"))
        if min(signal, error) < 0 or not math.isfinite(signal + error):
            raise ValueError("Invalid reference or error energy")
        value = 10 * math.log10((signal + 1e-7) / (error + 1e-7))
        if not math.isclose(value, scores["global_sdr_db"][name], rel_tol=0, abs_tol=1e-10):
            raise ValueError("Waveform SDR disagrees with the energy sums")
        vectors.append([median, value, signal, error])
    return np.asarray(vectors, dtype=np.float64).T


def _song_index(records):
    result = {r["track"]: r for r in records}
    if len(result) != len(records) or len(result) != 50:
        raise ValueError("Require fifty distinct complete songs")
    return result


def _endpoints(x, key):
    by_stem = (np.nanmedian if key == "museval" else np.mean)(x, axis=-2)
    return np.concatenate([by_stem, by_stem.mean(-1, keepdims=True)], axis=-1)


def songs(control, candidate):
    """Compare 50 full-song records with the same hashed mixture and references.

    Accept raw records from scripts/benchmark_full_songs.py. Return the
    difference of corpus estimates and paired song bootstrap intervals.
    The win counts use the mean of the four within-song differences.
    """
    a, b = map(_song_index, (control, candidate))
    if a.keys() != b.keys():
        raise ValueError("Different song inventories")
    rows = []
    for key in sorted(a):
        first, second = a[key], b[key]
        inputs = first["input_sha256"]
        if (first["frames"] != second["frames"] or first["frames"] < 44100
                or set(inputs) != {"mixture", *SOURCES} or inputs != second["input_sha256"]
                or any(not isinstance(h, str) or not h for h in inputs.values())):
            raise ValueError("Unmatched stereo input or reference")
        x, y = map(_score_vectors, (first, second))
        if not np.array_equal(x[2], y[2]):
            raise ValueError("Reference power changed")
        rows.append([x, y])
    values = np.array(rows)
    draws = np.random.default_rng(20261025).integers(50, size=(10000, 50))
    result = {}
    for j, name in enumerate(("museval", "waveform")):
        prev, new = values[:, 0, j], values[:, 1, j]
        base, after = (_endpoints(v, name) for v in (prev, new))
        if not np.isfinite([base, after]).all():
            raise ValueError("Undefined corpus statistic")
        interval = _endpoints(new[draws], name) - _endpoints(prev[draws], name)
        lo, hi = np.nanquantile(interval, [.025, .975], axis=0)
        delta = new - prev
        by_song = np.column_stack([delta, np.mean(delta, axis=1)])
        result[name] = {
            role: dict(control=float(base[i]), candidate=float(after[i]),
                       change=float(after[i] - base[i]),
                       interval=[float(lo[i]), float(hi[i])],
                       wins=int((by_song[:, i] > 0).sum()),
                       defined=int(np.isfinite(by_song[:, i]).sum()))
            for i, role in enumerate((*SOURCES, "overall"))}
    signal = values[:, 0, 2].sum()
    x, y = values[:, 0, 3], values[:, 1, 3]
    result["pooled"] = dict(control=float(_db(signal, x.sum())), candidate=float(_db(signal, y.sum())),
                            **_pooled(x, y))
    return result
