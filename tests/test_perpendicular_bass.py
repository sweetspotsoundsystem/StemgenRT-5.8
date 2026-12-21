"""Synthetic geometry, invariants, and ablations. These tests do not fit a model."""
import pytest
import torch

from stemgenrt import perpendicular_bass as model
from stemgenrt.rhythm_sum import pack


def sample(n, batch=2, seed=81):
    gen = torch.Generator().manual_seed(seed)
    x, d, b, v = torch.randn(4, batch, 2, n, generator=gen).unbind(0)
    return x, pack(x, d, b, v)


@pytest.mark.parametrize("n", [2048, 2171, 4096, 4353, 65536, 220544])
@pytest.mark.parametrize("scale", [0., 1.e-10, .5, 3.])
def test_exact_four_bounds_and_residual(n, scale):
    x, stem = sample(n)
    x = x * scale
    stem = pack(x, *(t * scale for t in stem.unbind(1)[:3]))
    features, h = model.analyze(x, stem)
    assert features.shape == (2, n // model.BLOCK, model.FEATURES)
    assert torch.isfinite(features).all() and torch.isfinite(h).all()
    assert not h[..., [0, -1]].count_nonzero()
    baseline = model.distances(x, stem)
    for c in (0., .1, .5, 1.):
        gain = torch.full(features.shape[:2], c)
        y, valid = model.correct(x, stem, h, gain)
        assert valid.all()
        if c == 0. or scale == 0.:
            assert torch.equal(y, stem)
        if c and scale:
            assert (model.distances(x, y) < baseline).all()
        assert torch.equal(y[:, (0, 2)], stem[:, (0, 2)])
        assert torch.equal(y[:, 3], x - ((y[:, 0] + y[:, 1]) + y[:, 2]))
        assert torch.equal(y[..., n // model.BLOCK * model.BLOCK:], stem[..., n // model.BLOCK * model.BLOCK:])
        assert (model.distances(x, y) <= baseline).all()


@pytest.mark.parametrize("relation", ["zero", "equal", "opposite", "near", "separate"])
def test_ill_conditioned_directions(relation):
    x, stem = sample(6144)
    b = stem[:, 1]
    parts = dict(zero=x*0, equal=x, opposite=-x, near=x*1.e-7+x, separate=stem[:, 0])
    y = pack(x, parts[relation], b, x*0.)
    h = model.geometry(x, y)
    assert torch.isfinite(h).all()
    out, _ = model.correct(x, y, h, torch.ones(2, 3))
    assert (model.distances(x, out) <= model.distances(x, y)).all()


@pytest.mark.parametrize("channel", [0, 1])
def test_two_perpendicular_signals_cancel(channel):
    x = torch.zeros(1, 2, model.BLOCK)
    x[0, channel, 512] = 1.
    spur = torch.zeros_like(x)
    spur[0, 1-channel, 323:453] = .25
    y = pack(x, torch.zeros_like(x), spur, torch.zeros_like(x))
    # The residual contains -spur. Both estimates can be corrected at once.
    h = model.geometry(x, y)
    out, safe = model.correct(x, y, h, torch.ones(1, 1))
    assert safe.all() and not out[:, 1].count_nonzero()
    assert torch.equal(out[:, 3], x)


def test_collinear_mistake_is_unidentifiable_by_this_transfer():
    x, _ = sample(2048)
    y = pack(x, x*0., x, x*0.)
    h = model.geometry(x, y)
    out, _ = model.correct(x, y, h, torch.ones(2, 1))
    assert torch.equal(y, out)


def test_single_bad_block_reverts_independently():
    x, y = sample(6144)
    h = model.geometry(x, y)
    h[1, 2] = 1.e5
    out, safe = model.correct(x, y, h, torch.ones(2, 3))
    assert safe.tolist() == [[True, True, True], [True, True, False]]
    assert torch.equal(out[1, ..., -2048:], y[1, ..., -2048:])
    assert (model.distances(x, out) <= model.distances(x, y)).all()


@pytest.mark.parametrize("field", ["length", "channels", "batch", "dtype", "dry_nan", "wet_inf", "residual"])
def test_wrong_inputs_are_rejected(field):
    x, y = sample(4096)
    if field == "length":
        x, y = x[..., :512], y[..., :512]
    if field == "channels":
        x = x[:, :1]
    if field == "batch":
        y = y[:1]
    if field == "dtype":
        y = y.double()
    if field == "dry_nan":
        x[0, 0, 0] = float("nan")
    if field == "wet_inf":
        y[1, 1, 1, -1] = float("inf")
    if field == "residual":
        y[:, 3] += 1.e-3
    with pytest.raises(ValueError):
        model.analyze(x, y)


@pytest.mark.parametrize("field", ["low", "high", "nan", "direction", "double", "shape"])
def test_bad_gain_rejected(field):
    x, y = sample(4096)
    h = model.geometry(x, y)
    a = torch.ones(2, 2)
    if field == "low":
        a[0, 0] = -.001
    if field == "high":
        a[0, 0] = 1.0001
    if field == "nan":
        a[0, 0] = float("nan")
    if field == "direction":
        h[0, 0, 0, 0] = float("inf")
    if field == "double":
        a = a.double()
    if field == "shape":
        a = a[..., None]
    with pytest.raises(ValueError):
        model.correct(x, y, h, a)


@torch.no_grad()
def test_equal_initialization_and_matched_information_control():
    x, y = sample(11*2048)
    f, _ = model.analyze(x, y)
    learned = model.heads("cpu").eval()
    assert learned["level"].specification()["parameters"] == learned["acoustic"].specification()["parameters"]
    for a, b in zip(learned["level"].parameters(), learned["acoustic"].parameters(), strict=True):
        assert torch.equal(a, b) and a.data_ptr() != b.data_ptr()
    # A synthetic path, with no optimization, verifies the information ablation.
    for net in learned.values():
        for parameter in net.parameters():
            parameter.zero_()
        net.net[0].weight[0, 17] = 1.
        net.net[2].weight[0, 0] = 1.
        net.net[-1].weight[0, 0] = 1.
    g = f.clone()
    g[..., 17] += 3.
    assert torch.equal(learned["level"](f), learned["level"](g))
    assert not torch.equal(learned["acoustic"](f), learned["acoustic"](g))
    outputs = list(model.alternatives(x, y, learned))
    assert [s[0] for s in outputs] == ["quarter", "full", *model.ARMS]
    with pytest.raises(ValueError):
        list(model.alternatives(x, y, {}))
    with pytest.raises(ValueError):
        model.Head("invalid", device="cpu")


@pytest.mark.parametrize("blocks", [1, 2, 5, 15, 64])
@pytest.mark.parametrize("arm", model.ARMS)
@torch.inference_mode()
def test_chunked_offline_application_has_the_full_neighborhood(blocks, arm):
    x, y = sample(30*2048 + 27)
    head = model.Head(arm, device="cpu").eval().requires_grad_(False)
    head.net[-1].weight.fill_(.3)
    f, h = model.analyze(x, y)
    reference = model.correct(x, y, h, head(f))[0]
    got = model.apply_offline(x, y, head, blocks_per_call=blocks)
    torch.testing.assert_close(got, reference, atol=2.e-6, rtol=2.e-6)
    assert (model.distances(x, got) <= model.distances(x, y)).all()
    assert torch.equal(got[..., -27:], y[..., -27:])
    assert torch.equal(got[:, (0, 2)], y[:, (0, 2)])


@pytest.mark.parametrize("n", [1, 127, 2047])
def test_chunked_deployment_leaves_short_inputs_unchanged(n):
    x, y = sample(n)
    head = model.Head("acoustic", device="cpu").eval().requires_grad_(False)
    assert torch.equal(model.apply_offline(x, y, head), y)
    y[:, -1] += .01
    with pytest.raises(ValueError):
        model.apply_offline(x, y, head)


@pytest.mark.parametrize("blocks", [0, -1, 2.5, False])
def test_deployment_rejects_invalid_chunk_sizes(blocks):
    x, y = sample(2048)
    head = model.Head("level", device="cpu")
    with pytest.raises(ValueError):
        model.apply_offline(x, y, head)
    with pytest.raises(ValueError):
        model.apply_offline(x, y, head.eval(), blocks_per_call=blocks)
