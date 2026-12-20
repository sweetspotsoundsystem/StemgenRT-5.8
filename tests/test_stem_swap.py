import json

import numpy as np
import pytest
import torch

from stemgenrt import stem_swap as swap
from stemgenrt import stem_swap_report


def passages():
    warm = 4096
    n = 32768
    rng = torch.Generator().manual_seed(73)
    fixed = .03 * torch.randn((2, n), generator=rng)
    parts = []
    for _ in range(2):
        drums, bass = .12 * torch.randn((2, 2, n), generator=rng)
        parts.append(dict(mixture=fixed+drums+bass, drums=drums, bass=bass))
    return warm, parts


def test_known_leakage_recovers_both_directions_and_physical_controls():
    warm, parts = passages()
    waves, truth, gain = swap.crossing(*parts, warm)
    assert 0 < gain <= 1 and torch.equal(waves[0], waves[4])
    masks = swap.reference_masks(*parts, warm)
    assert not np.any(masks["kick_attack"] & masks["bass_sustain"])
    assert masks["whole"].sum() == (waves.shape[-1]-warm-swap.START)//swap.HOP
    d, b = truth.unbind(1)
    v = torch.zeros_like(b)
    predicted_d, predicted_b = d + .1*b, b + .25*d
    y = torch.stack((predicted_d, predicted_b, v, waves[..., warm:]-(predicted_d+predicted_b)), dim=1)
    energy, controls = swap.statistics(y, waves, truth, warm, masks)
    assert max(controls.values()) < 2e-6
    for name, coefficient in (("drums_into_bass", .25), ("bass_into_drums", .1)):
        r = energy[name]["whole"]
        assert r["wrong_energy"]/r["changed_energy"] == pytest.approx(coefficient**2, abs=1e-8)
        assert r["changed_error"]/r["changed_energy"] < 1e-12
    row = {"crossings": [{"energy": energy}]}
    items = [dict(row, item={"root": name}) for name in ("a", "b")]
    report = stem_swap_report.summarize(items, 13)
    actual = report["whole"]["drums_into_bass_minus_reverse_db"]["mean"]
    assert actual == pytest.approx(20*np.log10(2.5), abs=1e-5)
    assert stem_swap_report.direction(report) == "drums_into_bass"
    json.dumps(report, allow_nan=False)


def test_impulse_and_steady_bass_proxies_are_disjoint_and_share_time_support():
    warm, parts = passages()
    n = parts[0]["bass"].shape[-1]
    t = np.arange(n)/44100
    steady = np.tile(.105 * np.sin(2*np.pi*87*t), (2, 1)).astype("float32")
    pulse = np.zeros_like(steady)
    start = warm + swap.START + 16*swap.HOP
    a = np.arange(3072)/44100
    pulse[:, start:start+len(a)] = .6*np.sin(2*np.pi*72*a)*np.exp(-40*a)
    refs = [{"bass": steady, "drums": pulse}, {"bass": steady*.85, "drums": pulse*.7}]
    masks = swap.reference_masks(*refs, warm)
    hop = (start-warm)//swap.HOP
    assert masks["kick_attack"][hop:hop+18].any()
    assert masks["bass_sustain"][-20:-5].all()
    assert not (masks["bass_sustain"] & masks["kick_attack"]).any()
    assert not masks["whole"][:swap.START//swap.HOP].any()


def test_silent_exchange_has_no_direction_and_corrupt_sham_is_detected():
    warm, parts = passages()
    waves, truth, _ = swap.crossing(parts[0], parts[0], warm)
    masks = swap.reference_masks(parts[0], parts[0], warm)
    d, b = truth.unbind(1)
    v = torch.zeros_like(d)
    y = torch.stack((d, b, v, waves[..., warm:]-d-b), dim=1)
    energy, _ = swap.statistics(y, waves, truth, warm, masks)
    rows = [dict(crossings=[{"energy": energy}], item={"root": "a"})]
    assert stem_swap_report.direction(stem_swap_report.summarize(rows, 1)) == "insufficient_active_artists"
    y[4, 0, :, -1] += .1
    with pytest.raises(ArithmeticError):
        swap.statistics(y, waves, truth, warm, masks)
