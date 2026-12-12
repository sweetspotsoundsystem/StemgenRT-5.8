"""Synthetic signal, alignment and causality checks without loading research weights."""
import numpy as np
import pytest
import torch
from torch.nn import functional as F

from stemgenrt import phase_carrier as method, phase_carrier_data as cfg
from stemgenrt import rate_shift_ensemble
from stemgenrt.specialist import SpecialistSeparator


def audio(n):
    return .1*torch.randn(1, 2, n, generator=torch.Generator().manual_seed(865))


def model(kind):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(776)
        return SpecialistSeparator(source=kind, band_width=16, global_width=16, layers=1).eval()


def test_grid_availability_and_taper():
    x = audio(384)
    i = torch.arange(x.size(-1))
    for d in method.OFFSETS:
        cap = (i//128 + 2)*128
        demand = ((i+d)//128 + 2)*128-d
        valid = method.weights(x, d, False)
        smooth = method.weights(x, d, True)
        assert torch.equal(valid.bool(), demand<=cap)
        assert valid.sum() == (128-d)*3
        assert (smooth>=0).all() and (smooth<=valid).all()
        assert smooth[0] == 0 and smooth[127-d] == 0 and smooth[18] == 1
    with pytest.raises(ValueError):
        method.weights(x, 128, False)


@pytest.mark.parametrize("kind", ["drums", "bass"])
@torch.inference_mode()
def test_origin_equivalence_and_no_future_information(kind):
    layer = model(kind)
    mix = audio(6144)
    end = 3328
    p, error = method.alternatives(layer,mix)
    assert len(error) == 3 and max(error) < 2.e-6
    assert torch.equal(p["base"],p["duplicate"])
    def separate(samples):
        y = method.standard.stream(layer, torch.from_numpy(samples)[None], "cpu", block=32768)[0].numpy()
        zero = np.zeros_like(y)
        return np.stack((y,zero,zero,samples-((y+zero)+zero)))
    full = rate_shift_ensemble.offline_views(mix[0].numpy(),separate,modes=("offset",))
    np.testing.assert_array_equal(full["offset"][0], p["full"][0].numpy())
    mix[..., end:] += .4
    later, _ = method.alternatives(layer,mix)
    for arm in method.LIVE:
        assert torch.equal(p[arm][..., :end-128], later[arm][..., :end-128]), arm
    assert not torch.equal(p["full"][..., :end-128], later["full"][..., :end-128])
    assert not layer.backbone._forward_hooks


@torch.inference_mode()
def test_unit_mask_reconstructs_dry_audio_on_available_samples():
    layer = model("bass")
    x = audio(2048)
    x[0,0,::128] += 1.
    extended = F.pad(x,(0,128))
    frames = torch.fft.irfft(method.spectrum(extended,layer.analysis_window), n=1024)
    for d in (0, *method.OFFSETS):
        y = method.align(method.synthesize(frames, layer, d), d, x.size(-1))
        ok = method.weights(x,d,False).bool() if d else torch.ones(x.size(-1),dtype=torch.bool)
        torch.testing.assert_close(y[...,ok], x[...,ok], rtol=2.e-5,atol=2.e-6)


def test_target_only_labels_and_phase_energy():
    signal = torch.zeros(4, 2, cfg.LENGTH)
    t = torch.arange(cfg.LENGTH)
    signal[0] = torch.sin(2*torch.pi*(t%64).float()/64)
    signal[1, :, cfg.START:cfg.START+256] = 1.
    mix = signal.sum(0)[None]
    masks = cfg.labels(signal)
    assert masks[0].all() and masks[2,0].all() and masks[1,1,0]
    assert not masks[1:, 2:].any() and not (masks[1] & masks[2]).any()
    estimates = {k:signal[None]*.75 for k in method.ARMS}
    estimates["carrier"] = signal[None]*.875
    row, curves = cfg.score(mix,signal,estimates)
    np.testing.assert_allclose(curves["error"][0,0].sum(-1),row["errors"]["base"],rtol=1.e-8)
    change = cfg.gains(row,"carrier")
    assert change["drums"]==pytest.approx(6.0206, abs=.001)
    assert change["other"] is None and change["four_stems"] is None


def test_addresses_are_reproducible_and_exclusive():
    songs = [dict(id="A",frames=2000000,artist="a"),dict(id="B",frames=1500000,artist="b")]
    prior = {"A":[(0,800000)]}
    selected = cfg.select(songs,prior,set())
    assert selected[0]["offsets"][0] >= 800000
    assert selected == cfg.select(songs[::-1], prior, set())
    with pytest.raises(ValueError):
        cfg.select(songs, prior, {"b"})
    with pytest.raises(ValueError):
        cfg.select(songs, {"A":[(0,2000000)]}, set())


def test_half_gain_decision_requires_positive_effect_and_no_stem_losses():
    from stemgenrt import phase_carrier_evaluation as experiment

    root = dict(item={"root":"a"}, mix=10., target=[1.]*4,
                errors={k:[1.]*4 for k in method.ARMS},
                jumps={k:[[1.,7.]]*4 for k in method.ARMS})
    root["errors"].update(full=[.81]*4, carrier=[.89]*4, recrop=[.95]*4)
    panel = experiment.paired([root]*16)
    assert experiment.qualifies(panel, "carrier")
    assert not experiment.qualifies(panel, "recrop")
    assert not experiment.qualifies(experiment.paired([root]*15), "carrier")
    root["errors"]["carrier"] = [.65,.65,.65,1.1]
    assert not experiment.qualifies(experiment.paired([root]*16), "carrier")


def test_transform_call_shapes_match_native_stream(monkeypatch):
    layer = model("bass")
    mix = audio(2*32768+128*5)
    sizes = []
    original = torch.fft.rfft

    def capture(samples,*args,**kwargs):
        sizes.append(samples.shape[-2])
        return original(samples,*args,**kwargs)

    monkeypatch.setattr(torch.fft,"rfft",capture)
    spectral = method.spectrum(mix,layer.analysis_window)
    assert sizes==[1,256,256,4]
    expected = method.inverse(torch.ones_like(spectral),spectral)
    y = method.synthesize(expected,layer)
    torch.testing.assert_close(y[...,128:],mix[...,:-128],rtol=2.e-5,atol=2.e-6)
