"""Sign and timing checks using a deterministic but polarity-dependent stereo separator."""
import numpy as np
import pytest

from stemgenrt import mirrored_phase as prior
from stemgenrt import offset_polarity as study
from stemgenrt import rate_shift_ensemble as ensemble


def separate(wave):
    tick = np.arange(wave.shape[-1], dtype="f") % 128. / 128.
    d = .125 * wave + .015 * tick
    b = .375 * np.roll(wave, 1, axis=-1) - .004
    v = .125 * wave[::-1] + wave**2
    return np.stack((d, b, v, wave - ((d + b) + v)))


def many(waves):
    return list(map(separate, waves))


def source(n, noncontiguous=False):
    a = np.random.default_rng(n).standard_normal((2, n)).astype("f") / 8.
    return a[:, ::-1] if noncontiguous else a


@pytest.mark.parametrize("n", (1, 13, 42, 43, 44, 84, 85, 86, 127, 128, 129, 1024, 8193, 153600))
@pytest.mark.parametrize("pattern", study.PATTERNS)
def test_three_physical_inputs(n, pattern):
    wave = source(n, noncontiguous=True)
    original = wave.copy()
    seen = []

    def serve(v):
        assert v.flags.c_contiguous
        seen.append(v.copy())
        return separate(v)

    result = study.separate(wave, serve, pattern=pattern)
    assert len(seen) == 3 and np.array_equal(original, wave)
    arms = study.views(wave, many)
    assert tuple(arms) == study.ARMS
    assert arms[pattern].tobytes() == result.tobytes()
    assert np.array_equal(result[3], wave - ((result[0] + result[1]) + result[2]))
    direct = []
    for y, shift, sign in zip(seen, (0, 43, 85), study.PATTERNS[pattern], strict=True):
        assert y.shape == (2, n + shift) and not y[:, :shift].any()
        assert not np.signbit(y[:, :shift]).any()
        assert np.array_equal(y[:, shift:], sign * wave)
        direct.append(sign * separate(y)[:3, :, shift:].astype("d"))
    d, b, v = direct
    np.testing.assert_allclose(result[:3], .5*d + .25*b + .25*v, rtol=2.e-7, atol=1.e-9)


@pytest.mark.parametrize("n", (1, 7, 16, 42, 85, 128, 201, 1023, 4096, 32768, 153600))
def test_controls_match_prior_and_sign_involution(n):
    x = source(n)
    calls = []

    def render(batch):
        calls.append(len(batch))
        return many(batch)

    out = study.views(x, render)
    flipped = study.views(-x, many)
    old = prior.views(x, many)
    assert calls == [3, 3]
    for key in ("original", "released", "equal"):
        assert out[key].tobytes() == old[key].tobytes()
    assert out["released"].tobytes() == ensemble.offline_views(x, separate, ("offset",))["offset"].tobytes()
    for a, b in (("signed", "opposite"), ("negative", "released"), ("six", "six"), ("paired", "paired")):
        assert np.array_equal(out[a], -flipped[b])
    for v in out.values():
        assert np.array_equal(v[3], x - ((v[0] + v[1]) + v[2]))
        assert v.dtype == np.float32 and v.shape == (4, 2, n)


@pytest.mark.parametrize("n", (1, 63, 85, 127, 128, 129, 32769))
def test_perfect_common_offset_cancellation(n):
    def response(x):
        z = np.ones_like(x)
        d, b, v = x + .125*z, -.5*z, .25*z
        return np.stack((d, b, v, x - ((d + b) + v)))

    x = np.zeros((2, n), dtype="f")
    x[0, ::5], x[1, -1] = .125, -.5
    result = study.views(x, lambda batch: list(map(response, batch)))
    for k in ("signed", "opposite", "six", "paired"):
        assert np.array_equal(result[k][0], x)
        assert not result[k][1:].any()
    assert result["released"][1].all()
    assert np.array_equal(study.separate(x, response), result["signed"])


@pytest.mark.parametrize("n", (1, 63, 128, 32769))
def test_odd_estimator_is_unchanged(n):
    def estimate(x):
        d, b, v = .25*x, .125*np.roll(x, 3, axis=-1), -.125*x
        return np.stack((d, b, v, x - ((d + b) + v)))
    x = source(n)
    trial = study.views(x, lambda batch: list(map(estimate, batch)))
    for key in (*study.PATTERNS, "six"):
        assert np.array_equal(trial[key], trial["released"])
    assert np.array_equal(trial["original"], trial["paired"])


@pytest.mark.parametrize("index", range(6))
@pytest.mark.parametrize("defect", ("missing", "extra", "value", "channels", "type", "residual"))
def test_all_physical_waveforms_checked(index, defect):
    count = 0

    def render(batch):
        nonlocal count
        values = many(batch)
        if count == index // 3:
            i = index % 3
            if defect == "missing":
                values.pop(i)
            elif defect == "extra":
                values.append(values[i])
            elif defect == "value":
                values[i][0, 0, 0] = np.nan
            elif defect == "type":
                values[i] = values[i].astype("d")
            elif defect == "residual":
                values[i][3, 0, -1] += .01
            else:
                values[i] = values[i][:, :1]
        count += 1
        return values

    with pytest.raises(ValueError):
        study.views(source(129), render)


@pytest.mark.parametrize("kind", ("mono", "bad", "nan", "empty", "type", "pattern"))
def test_invalid_inputs(kind):
    x = source(12)
    if kind == "mono":
        x = x[:1]
    elif kind == "bad":
        x = x[None]
    elif kind == "nan":
        x[-1, -1] = np.inf
    elif kind == "empty":
        x = x[:, :0]
    elif kind == "type":
        x = x.astype("d")
    with pytest.raises(ValueError):
        study.separate(x, separate, pattern="six" if kind == "pattern" else "signed")
