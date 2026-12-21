"""Independent checks of physical arithmetic and endpoint conventions."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from stemgenrt import rate_shift_ensemble as ensemble
from stemgenrt import whole_file_bass as method
from stemgenrt import whole_file_bass_evaluation as playback
from stemgenrt import whole_file_bass_metrics as score


def images(x):
    d, b, v = x / 8., x * .975, -x / 2.
    return torch.stack((d, b, v, x - ((d + b) + v)))


@pytest.mark.parametrize("length", (1, 2, 63, 127, 128, 4095, 4096, 4097, 8191, 8192, 8201,
                                     44100, 196607, 196608, 196609, 200704, 393217))
@pytest.mark.parametrize("signal", ("random", "dc", "impulses", "nyquist", "silence"))
def test_spectrum_equals_direct_windows(length, signal):
    x = np.random.default_rng(length).standard_normal((2, length)).astype("f")
    if signal == "dc":
        x.fill(.05)
    elif signal == "impulses":
        x.fill(0.)
        x[0, 0], x[1, -1] = .2, -.75
    elif signal == "nyquist":
        x[:, ::2], x[:, 1::2] = .1, -.1
    elif signal == "silence":
        x.fill(0.)
    mix = torch.from_numpy(x)
    out = images(mix)
    p = method.profile(mix, out, "cpu")
    pad = np.pad(x.astype("d"), ((0, 0), (4096, 4096)))
    grid = range(0, length, 4096)
    assert len(grid) == p["centers"]
    frames = np.stack([pad[:, center:center + 8192] for center in grid])
    z = np.fft.rfft(frames * np.hanning(8193)[:-1])
    w = np.square(np.abs(z)).sum((0, 1))
    w[1:-1] *= 2.
    np.testing.assert_allclose([p["low"], p["total"]],
                               [w[np.fft.rfftfreq(8192, 1. / 44100.) < 250.].sum(), w.sum()],
                               rtol=5.e-11, atol=1.e-13)
    approx = out.numpy().astype("d")
    np.testing.assert_allclose([p["energy"], p["bass_error"], p["other"]],
                               [np.square(x.astype("d")).sum(), np.square(x - approx[1]).sum(),
                                np.square(approx[3]).sum()], rtol=1.e-12)
    if signal == "silence":
        assert not any(p["selected"].values())


@pytest.mark.parametrize("threshold,index", ((.01, 0), (.001, 1), (.0001, 2)))
@pytest.mark.parametrize("above", (True, False))
def test_error_threshold(threshold, index, above):
    error = float(np.nextafter(threshold, 1.)) if above else threshold
    hits = list(method.decide(50000, 1., error, .11, .5).values())
    assert hits == [j < index + int(not above) for j in range(3)]


@pytest.mark.parametrize("energy,other,share,hits", (
    (1., .1, .5, False), (1., .1000001, .5, True), (1., .11, .4999999, False),
    (.999999, .11, .5, False), (1., .11, .5, True), (0., 1., 1., False)))
def test_other_rms_and_spectrum_boundaries(energy, other, share, hits):
    assert all(v is hits for v in method.decide(50000, energy, 0., other, share).values())


@pytest.mark.parametrize("index", range(5))
@pytest.mark.parametrize("bad", (-1, float("nan"), float("inf"), True))
def test_bad_statistics(index, bad):
    args = [100, 1., .001, .11, .5]
    args[index] = bad
    with pytest.raises(ValueError):
        method.decide(*args)


@pytest.mark.parametrize("bad", ("nan", "mix", "wrong", "mono", "shape", "other", "dtype", "empty"))
def test_valid_audio_required(bad):
    x = torch.ones(2, 128)
    y = images(x)
    if bad == "nan":
        y[0, 0, 0] = float("nan")
    if bad == "mix":
        x[1, -1] = float("inf")
    if bad == "wrong":
        y = y[1:]
    if bad == "mono":
        x, y = x[:1], y[:, :1]
    if bad == "shape":
        y = y[..., :-1]
    if bad == "other":
        y[-1, -1, -1] += .125
    if bad == "dtype":
        y = y.double()
    if bad == "empty":
        x, y = x[:, :0], y[..., :0]
    with pytest.raises(ValueError):
        method.profile(x, y, "cpu")


@pytest.mark.parametrize("n", (1, 8, 127, 128, 131, 256, 4095, 44100))
def test_residual_identity_and_three_starts(n):
    x = torch.randn((2, n), generator=torch.Generator().manual_seed(n))

    def separate(w):
        i = torch.from_numpy(w)
        return images(i.roll(3, -1))[:3].numpy()

    def render(w):
        d, b, v = separate(w)
        return np.stack((d, b, v, w - ((d + b) + v)))

    def many(waves):
        assert [a.shape[1] - n for a in waves] == [0, 43, 85]
        for a in waves:
            assert np.array_equal(a[:, -n:], x.numpy())
            assert not a[:, :-n].any()
        return list(map(render, waves))

    old = playback.released(x.numpy(), SimpleNamespace(render_many=many))
    oracle = ensemble.offline_views(x.numpy(), render, ("offset",))["offset"]
    assert old.numpy().tobytes() == oracle.tobytes()
    original = old.clone()
    new = method.quarter(x, old)
    assert torch.equal(original, old)
    assert new[1].numpy().tobytes() == old[1].numpy().tobytes()
    assert torch.equal(new[[0, 2]], old[[0, 2]] / 4.)
    assert torch.equal(new[3], x - ((new[0] + new[1]) + new[2]))


@pytest.mark.parametrize("kind", score.KINDS)
def test_no_dry_or_truth_substitution(kind):
    media = {k: torch.randn(2, 2049, generator=torch.Generator().manual_seed(i))
             for i, k in enumerate(("mixture", *score.ROLES))}
    old = {k: v.clone() for k, v in media.items()}
    x, truth, scale = playback.physical(media, kind, "cpu")
    if kind in score.PAIRS:
        role, db, sign = score.PAIRS[kind]
        k = score.ROLES.index(role)
        assert scale * sign > 0. and truth[1] is media["bass"]
        assert torch.equal(x, truth[1] + truth[k]) and torch.equal(truth[k], media[role] * scale)
        assert sum(t is None for t in truth) == 2
        ratio = float(truth[k].double().square().sum() / truth[1].double().square().sum())
        assert ratio == pytest.approx(10. ** (db / 10.), rel=2.e-7)
    else:
        assert scale is None
        if kind == "natural":
            assert x is media["mixture"] and all(truth[i] is media[k] for i, k in enumerate(score.ROLES))
        else:
            k, v = kind.split("_")
            expected = media[k] if v == "solo" else media["mixture"] - media[k]
            assert torch.equal(x, expected)
            for i, role in enumerate(score.ROLES):
                assert truth[i] is (media[role] if ((k == role) == (v == "solo")) else None)
    assert all(torch.equal(old[k], value) for k, value in media.items())


@pytest.mark.parametrize("error", ("sign", "db", "bool", "first", "second", "mono", "dtype", "nan", "frames"))
def test_backing_rejects_bad_source(error):
    a, b = torch.ones(2, 17), torch.ones(2, 17)
    if error == "first":
        a.zero_()
    if error == "second":
        b.zero_()
    if error == "mono":
        a, b = a[:1], b[:1]
    if error == "dtype":
        b = b.double()
    if error == "nan":
        b[1, 0] = float("nan")
    if error == "frames":
        a = a[:, :-1]
    with pytest.raises(ValueError):
        method.mix_backing(a, b, 20 if error == "db" else -20, {"sign": 0, "bool": True}.get(error, 1), "cpu")
