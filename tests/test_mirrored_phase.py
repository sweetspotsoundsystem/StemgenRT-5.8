"""Independent two-sided DFT, exact control replay, residual and input contracts."""
import numpy as np
import pytest

from stemgenrt import mirrored_phase as phase
from stemgenrt.rate_shift_ensemble import offline_views


def wave(n):
    return np.random.default_rng(n).standard_normal((2, n)).astype("f") * np.float32(.12)


def rotate(x, theta):
    bins = np.fft.fftfreq(x.shape[-1])
    phasor = np.exp(1j * theta * np.sign(bins))
    phasor[bins == -.5] = 1.
    out = np.fft.ifft(np.fft.fft(x.astype("d")) * phasor)
    assert np.max(np.abs(out.imag)) < 2.e-12
    return out.real


@pytest.mark.parametrize("n", [1, 2, 3, 17, 42, 85, 127, 128, 129, 1023, 1024, 1025, 2881, 153600])
def test_folded_opposites_and_round_trip(n):
    x = wave(n)[:, ::-1]
    original = x.copy()
    a, b = phase.encode(x)
    full = np.concatenate((x, x[:, ::-1]), -1)
    for angle, result in ((1., a), (-1., b)):
        assert result.dtype == np.float32 and result.flags.c_contiguous
        ref = rotate(full, angle * 2 * np.pi / 3)[:, :n]
        np.testing.assert_allclose(result, ref, atol=3.e-8, rtol=1.e-7)
    energy = lambda y: np.sum(y.astype("d")**2, axis=-1)
    np.testing.assert_allclose(energy(a) + energy(b), 2 * energy(x), rtol=1.5e-7)
    np.testing.assert_allclose(phase.decode(a, b), x, atol=5.e-8, rtol=2.e-7)
    np.testing.assert_array_equal(original, x)


@pytest.mark.parametrize("n", [1, 2, 17, 34, 128, 129, 4097])
def test_arbitrary_two_estimates_including_real_nyquist(n):
    # An unequal model output pair need not be a valid encoded signal.
    x = np.stack([wave(n), -wave(n)])
    y = x[..., ::-1] * np.float32(.3)
    u = rotate(np.concatenate([x, y[..., ::-1]], -1), -2 * np.pi / 3)
    np.testing.assert_allclose(phase.decode(x, y), .5 * (u[..., :n] + u[..., n:][..., ::-1]), atol=1.e-12)


@pytest.mark.parametrize("n", [2, 85, 128, 501, 4410])
def test_channel_crosstalk_and_end_impulses(n):
    x = np.zeros((2, n), np.float32)
    x[0, 0], x[0, -1] = .5, -.125
    a, b = phase.encode(x)
    assert not a[1].any() and not b[1].any()
    np.testing.assert_allclose(phase.decode(a, b), x, atol=2.e-8)


def stems(x):
    q = (np.arange(x.shape[-1], dtype="f") % 128) / np.float32(128)
    d, b, v = np.tanh(x) * q, .25 * x, -.1 * x**2
    return np.stack((d, b, v, x - ((d + b) + v)))


@pytest.mark.parametrize("n", [1, 19, 85, 128, 129, 1017, 8193])
def test_seven_shared_calls_match_three_origin_recipe(n):
    x = wave(n)
    original = x.copy()
    lengths = []
    def batched(waves):
        lengths.append([t.shape[-1] for t in waves])
        return [stems(t) for t in waves]
    result = phase.views(x, batched)
    assert tuple(result) == phase.ARMS
    assert lengths == [[n, n+43, n+85], [n, n, n+43, n+85]]
    control = offline_views(x, stems, ("offset",))
    np.testing.assert_array_equal(result["original"], control["original"])
    np.testing.assert_array_equal(result["released"], control["offset"])
    np.testing.assert_array_equal(x, original)
    for item in result.values():
        assert item.dtype == np.float32 and item.shape == (4, 2, n)
        np.testing.assert_array_equal(item[3], x-((item[0]+item[1])+item[2]))
    called = []
    def one(w):
        called.append(w.copy())
        return stems(w)
    np.testing.assert_array_equal(result[phase.PRIMARY], phase.render(x, one))
    assert [j.shape[-1] for j in called] == [n, n+43, n+85]
    np.testing.assert_array_equal(called[0], x)
    for t, shift, value in zip(called[1:], (43, 85), phase.encode(x), strict=True):
        assert not t[:, :shift].any()
        np.testing.assert_array_equal(t[:, shift:], value)


@pytest.mark.parametrize("n", [1, 31, 512, 3841])
def test_equal_weights_and_combined_controls(n):
    x = wave(n)
    res = phase.views(x, lambda waves: list(map(stems, waves)))
    direct = stems(x)[:3].astype("d")
    for name, rotated, pad, weight in [
            ("equal", False, True, 1/3), ("weighted", True, True, .5),
            ("rotated", True, False, 1/3), ("mixed", True, True, 1/3)]:
        pair = phase.encode(x) if rotated else (x, x)
        values = [stems(np.pad(w, ((0, 0), (s, 0))))[:3, :, s:]
                  for w, s in zip(pair, (43, 85) if pad else (0, 0), strict=True)]
        folded = phase.decode(*values) if rotated else np.mean(values, axis=0, dtype="d")
        mean = weight * direct + (1-weight) * folded
        np.testing.assert_allclose(res[name][:3], mean, atol=3.e-8, rtol=1.e-7)


@pytest.mark.parametrize("n", [1, 8, 43, 101, 1025, 32001])
def test_perfect_separator_and_dc(n):
    def linear(x):
        return np.stack((x, x*0, x*0, x*0))
    x = wave(n)
    y = phase.render(x, linear)
    np.testing.assert_allclose(y[0], x, atol=3.e-8, rtol=1.e-7)
    assert not y[1:3].any()
    dc = np.full_like(x, .125)
    for w in phase.encode(dc):
        np.testing.assert_array_equal(w, dc)


@pytest.mark.parametrize("x", [np.zeros(7, "f"), np.zeros((1, 4), "f"), np.zeros((2, 0), "f"),
                               np.zeros((2, 4), "d"), np.full((2, 3), np.inf, "f"),
                               np.full((2, 3), np.nan, "f")])
def test_invalid_wave(x):
    with pytest.raises(ValueError):
        phase.encode(x)
    with pytest.raises(ValueError):
        phase.decode(x, x)
    with pytest.raises(ValueError):
        phase.views(x, lambda _: [])


def test_different_lengths_and_invalid_separator():
    x = wave(7)
    with pytest.raises(ValueError):
        phase.decode(x, wave(8))
    with pytest.raises(ValueError):
        phase.views(x, lambda waves: [stems(t) for t in waves[:-1]])
    for f in (lambda w: w, lambda w: stems(w).astype("d"),
              lambda w: stems(w) + 1, lambda w: np.full_like(stems(w), np.nan)):
        with pytest.raises(ValueError):
            phase.views(x, lambda waves: list(map(f, waves)))
        with pytest.raises(ValueError):
            phase.render(x, f)


def test_float32_overflow_fails_closed():
    x = np.full((2, 32), np.finfo("f").max, "f")
    x[:, 16:] *= -1
    with pytest.raises(ArithmeticError):
        phase.encode(x)
