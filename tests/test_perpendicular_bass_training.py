"""Check the correction objective with fixed synthetic tensors and no optimizer calls."""
import pytest
import torch

from stemgenrt import perpendicular_bass as model, perpendicular_bass_training as protocol
from stemgenrt.rhythm_sum import pack


@pytest.mark.parametrize("kind", protocol.KINDS)
def test_physical_conditions_use_the_entire_input_including_history(kind):
    stem = torch.randn(4, 2, 99)
    x = stem.sum(0) + 1.e-4
    media = dict(zip(protocol.metrics.ROLES, stem, strict=True), mixture=x)
    wave, truth = protocol.physical(media, kind)
    assert torch.equal(media["mixture"], x)
    if kind == "quiet_backing":
        assert torch.equal(wave, stem[3] + .125 * (x - stem[3]))
        assert torch.equal(truth[3], stem[3])
        assert torch.equal(truth[:3], .125 * stem[:3])
    if kind == "natural":
        assert torch.equal(wave, x) and torch.equal(truth, stem)
    if kind == "bass_absent":
        assert torch.equal(wave, x - stem[1]) and not truth[1].count_nonzero()
    if kind.endswith("_solo"):
        i = 1 if kind == "bass_solo" else 3
        assert torch.equal(wave, stem[i]) and torch.equal(truth.sum(0), wave)
    with pytest.raises(ValueError):
        protocol.physical(media, "reconstructed")


@pytest.mark.parametrize("seed", [20, 510])
@pytest.mark.parametrize("first", [0, protocol.corpus.WARM])
@pytest.mark.parametrize("strength", [0., .5, 1., "varied"])
def test_quadratic_risk_matches_direct_two_source_energy(seed, first, strength):
    gen = torch.Generator().manual_seed(seed)
    n = first + protocol.corpus.SCORED
    x, d, b, v = torch.randn(4, 1, 2, n, generator=gen).unbind(0)
    estimates = pack(x, d, b, v)
    reference = torch.randn(estimates.shape, generator=gen)
    h = model.geometry(x, estimates)
    coeff = protocol.moments(x, estimates, h, reference, first)
    gain = torch.rand(1, protocol.BLOCKS, generator=gen, dtype=torch.float64)
    if strength != "varied":
        gain.fill_(strength)
    reported = (gain.square() * coeff[..., 0] + gain * coeff[..., 1]).sum(1)
    correction = (gain[..., None, None] * h[:, -protocol.BLOCKS:]).transpose(-2, -3).flatten(-2)
    expected = []
    for k, sign in ((1, 1.), (3, -1.)):
        current = estimates[:, k, :, first:].double() - reference[:, k, :, first:].double()
        energy = current.square().sum((-2, -1))
        delta = (current + sign * correction).square().sum((-2, -1)) - energy
        expected.append(delta / (energy + .005 * x[..., first:].double().square().sum((-2, -1))))
    torch.testing.assert_close(reported, sum(expected)/2., atol=2.e-14, rtol=2.e-12)


def test_no_reference_can_reach_network_features():
    x, d, b, v = torch.randn(4, 1, 2, protocol.corpus.LENGTH)
    estimates = pack(x, d, b, v)
    f, h = model.analyze(x, estimates)
    a = protocol.moments(x, estimates, h, estimates, protocol.corpus.WARM)
    f2, h2 = model.analyze(x, estimates)
    b = protocol.moments(x, estimates, h, torch.zeros_like(estimates), protocol.corpus.WARM)
    assert torch.equal(f, f2) and torch.equal(h, h2) and not torch.equal(a, b)
    with pytest.raises(ValueError):
        protocol.moments(x, estimates, h, estimates, 1)


def test_silent_block_finite_zero_risk():
    x = torch.zeros(1, 2, protocol.corpus.LENGTH)
    stems = pack(x, x, x, x)
    f, h = model.analyze(x, stems)
    a = protocol.moments(x, stems, h, stems, protocol.corpus.WARM)
    assert not a.count_nonzero()
    assert protocol.risk(torch.ones(10, f.size(1)), a.repeat(10, 1, 1)) == 0.


@pytest.mark.parametrize("kind", range(len(protocol.KINDS)))
def test_registered_example_weights_and_warmup_mask(kind):
    a = torch.zeros(10, protocol.BLOCKS, 2)
    a[kind, 10] = torch.tensor([2., 1.])
    gain = torch.full((10, 75), .5)
    gain[:, :43] = 1.
    expected = .5 * protocol.WEIGHTS[kind]
    assert protocol.risk(gain, a).item() == pytest.approx(expected, abs=1.e-8)
    with pytest.raises(ValueError):
        protocol.risk(gain[:-1], a)
    with pytest.raises(ValueError):
        protocol.risk(gain, a[:, :-1])


def test_refuse_cpu_and_stop_before_optimizer_initialization(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    def no_optimizer(*args, **kwargs):
        raise AssertionError("An optimizer must never be constructed here")
    monkeypatch.setattr(torch.optim, "AdamW", no_optimizer)
    flag = tmp_path / "stop.json"
    p = dict(stop_files=[str(flag)], gpu_uuid="unavailable")
    with pytest.raises(RuntimeError, match="GPU"):
        protocol.Training(p)
    flag.write_text("{}")
    with pytest.raises(SystemExit):
        protocol.Training(p)


@pytest.mark.parametrize("field", ["batch_size", "seed", "fit_device", "score_device", "optimizer_updates",
                                   "analytic_fits", "arms", "learning_rate", "decay", "ema", "training", "schema"])
def test_changed_fit_control_rejected_before_opening_the_music(field, tmp_path):
    import json
    p = dict(protocol.CONFIG, training=protocol.TRAINING, schema=protocol.SCHEMA)
    p[field] = None
    a = tmp_path / "trial.json"
    a.write_text(json.dumps(p))
    with pytest.raises(ValueError, match="plan"):
        protocol.validate(p, a, protocol.sha(a))


def test_registered_identity_probe_cannot_become_a_gpu_run():
    with pytest.raises(RuntimeError, match="identity"):
        protocol.require_cuda({"identity_check_only":True})


@pytest.mark.parametrize("case", ["valid", "changed_raw", "changed_ema", "wrong_plan",
                                  "wrong_clip_order", "changed_step", "wrong_device", "bad_role"])
def test_deployment_verifies_synthetic_endpoint_without_loading_an_optimizer(tmp_path, case, monkeypatch):
    # These are initialized test weights and synthetic metadata. Nothing is trained.
    p = dict(order=[[0, 1], [2, 3]], peers={}, training_runtime={"synthetic":True})
    digest = "a"*64
    init = model.heads("cpu")
    state = {k:v.detach().clone() for k,v in init.state_dict().items()}
    checksum = protocol.checkpoint.state_sha256(state)
    identity = dict(plan_sha256=digest, device="cuda:0", peers={}, schema=protocol.SCHEMA,
                    runtime=p["training_runtime"], features_sha256="b"*64)
    history = [dict(batch=ids, device="cuda:0") for ids in p["order"]]
    raw = {k:v.clone() for k,v in state.items()}
    if case == "changed_raw":
        raw[next(iter(raw))] += .1
    if case == "changed_ema":
        state[next(iter(state))] += .1
    if case == "wrong_clip_order":
        history[0]["batch"] = [3, 2]
    if case == "wrong_device":
        history[0]["device"] = "cpu"
    torch.save(dict(identity=identity, raw=raw, ema=state, step=1 if case=="changed_step" else 2,
                    history=history), tmp_path/"current.pt")
    protocol.save(tmp_path/"replay.json", dict(**identity, step=2, metrics=history[1], exact=True))
    protocol.save(tmp_path/"endpoint.json", dict(identity=identity, updates=2,
        replay_sha256=protocol.sha(tmp_path/"replay.json"), checkpoint_sha256=protocol.sha(tmp_path/"current.pt"),
        hashes=dict(raw=checksum, ema=checksum), weight_role="raw" if case=="bad_role" else "ema",
        arms={k:v.specification() for k,v in init.items()}))
    def forbidden(*args, **kwargs):
        raise AssertionError("Inference must not create an optimizer")
    monkeypatch.setattr(torch.optim, "AdamW", forbidden)
    if case == "valid":
        got = protocol.deploy(p, digest, tmp_path, "cpu")
        assert not got.training and all(not t.requires_grad for t in got.parameters())
        assert protocol.checkpoint.state_sha256(got.state_dict()) == checksum
    else:
        with pytest.raises(ValueError):
            protocol.deploy(p, "b"*64 if case=="wrong_plan" else digest, tmp_path, "cpu")
