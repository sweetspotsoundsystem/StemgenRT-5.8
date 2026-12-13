"""Synthetic waveform and interpolation tests. These use fixed numbers without any fitting."""
import numpy as np
import pytest
import torch

from stemgenrt import disagreement_fusion as model

LENGTHS = (1, 127, 128, 129, 1023, 1024, 1025, 1026, 2047, 2048, 2049, 6145)


def signal(n):
    t = torch.arange(n, dtype=torch.float32)
    return torch.stack((.1 * torch.cos(t * .11), .1 * torch.sin(t * .17)))


def separate(x):
    drums = .25 * x
    bass = .125 * x
    vocals = .5 * x
    return np.stack((drums, bass, vocals, x - ((drums + bass) + vocals)))


@pytest.mark.parametrize("n", LENGTHS)
def test_interpolation_at_true_centres(n):
    count = (n + 1023) // 1024
    x = torch.rand((2, count, 3), dtype=torch.float64, generator=torch.Generator().manual_seed(n))
    result = model.interpolate(x, n)
    centres = [(start + min(start + 1024, n) - 1.) / 2. for start in range(0, n, 1024)]
    for i in range(2):
        for j in range(3):
            expected = np.interp(np.arange(n), centres, x[i, :, j].numpy())
            np.testing.assert_allclose(result[i, 0, :, j].numpy(), expected, atol=1e-15, rtol=1e-14)


@pytest.mark.parametrize("n", LENGTHS)
@pytest.mark.parametrize("tag", ("reverse_size", "disagreement"))
def test_energy_formula_and_short_tail(n, tag):
    x = signal(n)
    rand = torch.Generator().manual_seed(n)
    u, v = [torch.randn((2, 2, n, 3), generator=rand, dtype=torch.float64) for _ in range(2)]
    q = model.reliability(x, u, v, tag)
    for i, start in enumerate(range(0, n, model.BLOCK)):
        end = min(n, start + model.BLOCK)
        dry = x[:, start:end].double().square().sum()
        floor = dry * 1.e-8 + 2.e-12 * (end - start)
        backward = u[:, :, start:end].square().sum((1, 2))
        shift = 4. * v[:, :, start:end].square().sum((1, 2))
        level = shift if tag == "disagreement" else dry * .01
        expected = level / (backward + level + floor)
        torch.testing.assert_close(q[:, i], expected, rtol=1.e-13, atol=1.e-14)
    assert (q >= 0.).all() and (q <= 1.).all()
    torch.testing.assert_close(q, model.reliability(x.flip(0), u.flip(1), -v.flip(1), tag), rtol=1.e-13, atol=1.e-14)


@pytest.mark.parametrize("n", (128, 1024, 1025, 55296))
def test_dry_and_nonvarying_cues(n):
    y = torch.ones((2, 2, n, 3), dtype=torch.float64)
    z = torch.zeros_like(y)
    x = torch.zeros((2, n))
    assert torch.count_nonzero(model.reliability(x, z, z, "disagreement")) == 0
    assert torch.count_nonzero(model.reliability(x, z, y, "reverse_size")) == 0
    assert torch.count_nonzero(model.reliability(x, y, z, "disagreement")) == 0
    assert torch.all(model.reliability(x, y, y, "disagreement") > 0.)
    assert torch.equal(model.reliability(x, y, y, "reverse_size"),
                       model.reliability(x, y, None, "reverse_size"))


@pytest.mark.parametrize("n", LENGTHS)
@pytest.mark.parametrize("q", [0., .125, .5, 1.])
def test_equal_endpoints_reduce_to_constant(n, q):
    u = torch.randn((2, 2, n, 3), dtype=torch.float64, generator=torch.Generator().manual_seed(n))
    weight = torch.full((2, (n + 1023) // 1024, 3), q, dtype=torch.float64)
    f = model.design(u, weight)
    assert f.shape == (2, 2, n, 6)
    torch.testing.assert_close(f[..., :3] + f[..., 3:], model.design(u, None))
    torch.testing.assert_close(f[..., 3:], u * q)


@pytest.mark.parametrize("n", LENGTHS)
@pytest.mark.parametrize("dim", [6, 12])
def test_unchanged_drums_residual_and_distances(n, dim):
    x = signal(n)
    baseline = torch.from_numpy(separate(x.numpy()))
    design = torch.randn((2, 2, n, dim // 2), generator=torch.Generator().manual_seed(n),
                         dtype=torch.float64) * .015
    gains = torch.linspace(0., .5, dim, dtype=torch.float64)
    y, proof = model.estimate(x, baseline, design, gains)
    assert torch.equal(baseline[0].view(torch.int32), y[0].view(torch.int32))
    assert torch.equal(y[3], x - ((y[0] + y[1]) + y[2]))
    assert proof["blocks"] == (n + 1023) // 1024 and proof["violations"] == 0
    for i in range(0, n, 1024):
        part = slice(i, i + 1024)
        for centre in (0., x[:, part].double()):
            old = (baseline[..., part].double() - centre).square().sum((-1, -2))
            new = (y[..., part].double() - centre).square().sum((-1, -2))
            assert (new <= old + 1.e-12).all()


@pytest.mark.parametrize("n", [127, 128, 1024, 1025, 32767, 32768, 32769, 65537])
@pytest.mark.parametrize("tag", model.METHODS)
def test_exact_four_passes_without_an_extra_separator_call(n, tag):
    x = signal(n).numpy()
    calls = []
    def callback(wave):
        calls.append(wave.shape[1])
        return separate(wave)
    out = model.render_fitted(x, callback, [.25] * model.METHODS[tag], method=tag, device="cpu")
    assert calls == [n, n + 43, n + 85, n]
    assert np.array_equal(out, separate(x))


@pytest.mark.parametrize("tag", ["constant", "reverse_size", "disagreement"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1e-12, .50000001])
def test_no_render_for_invalid_weights(tag, bad):
    def fail(wave):
        pytest.fail("Unexpected render")
    with pytest.raises(ValueError):
        model.render_fitted(signal(128).numpy(), fail, [bad]*model.METHODS[tag], method=tag, device="cpu")


@pytest.mark.parametrize("bad", ["shape", "dtype", "nan", "negative", "above", "empty"])
def test_invalid_interpolation(bad):
    q = torch.zeros((2, 1, 3), dtype=torch.float64)
    if bad == "shape":
        q = q[:, 0]
    if bad == "dtype":
        q = q.float()
    if bad in ("nan", "negative", "above"):
        q[0, 0, 0] = {"nan": float("nan"), "negative": -.01, "above": 1.001}[bad]
    with pytest.raises(ValueError):
        model.interpolate(q, 0 if bad == "empty" else 129)


def test_two_ends_can_trust_different_instruments():
    n = 2048
    backward = torch.ones((2, 2, n, 3), dtype=torch.float64)
    cue = torch.zeros_like(backward)
    cue[0, :, :1024, 1] = .5
    cue[1, :, 1024:, 2] = 2.
    q = model.reliability(signal(n), backward, cue, "disagreement")
    assert (q > 0).sum().item() == 2
    assert abs(q[0, 0, 1].item() - .5) < 1.e-8
    assert q[1, 1, 2] > .94
    w = model.interpolate(q, n)
    assert (w[0, 0, 1:, 1] <= w[0, 0, :-1, 1]).all()
    assert (w[1, 0, 1:, 2] >= w[1, 0, :-1, 2]).all()


@pytest.mark.parametrize("tag", model.METHODS)
@pytest.mark.parametrize("tail", [1, 513, 1024, 2049])
def test_design_crosses_chunk_boundary_with_neighbouring_blocks(monkeypatch, tag, tail):
    frames = 2 * model.CHUNK + tail
    wave = signal(frames).numpy()

    def callback(x):
        i = np.arange(x.shape[1], dtype=np.float32)
        drums = x * .15
        bass = x * (.2 + .1 * np.sin(.017 * i))
        vocals = x * (.31 - .2 * np.cos(.003 * i))
        return np.stack((drums, bass, vocals, x - ((drums + bass) + vocals)))

    single, base, reverse = model.full.members(wave, callback)
    x, a, b, r = (torch.from_numpy(v) for v in (wave, single, base, reverse))
    _, expected = next(model.features(x, a, b, r, 0, frames, [tag]))
    assert expected.abs().max() > 1.e-4
    pieces = []
    estimate = model.estimate

    def capture(dry, released, matrix, coefficients):
        pieces.append(matrix.clone())
        return estimate(dry, released, matrix, coefficients)

    monkeypatch.setattr(model, "estimate", capture)
    weights = np.linspace(.01, .49, model.METHODS[tag])
    result = model.render_fitted(wave, callback, weights, method=tag, device="cpu")
    assert [v.shape[2] for v in pieces] == [model.CHUNK, model.CHUNK, tail]
    torch.testing.assert_close(torch.cat(pieces, 2), expected, rtol=1.e-9, atol=1.e-13)
    assert np.array_equal(result[0], base[0])
    assert np.array_equal(result[3], wave - ((result[0] + result[1]) + result[2]))
