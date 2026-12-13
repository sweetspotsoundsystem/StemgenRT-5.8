"""Fixed stereo comparisons and threshold checks for the offline spectrum rule."""
import math
import numpy as np
import pytest
import torch

from stemgenrt import bass_spectrum_agreement as rule
from stemgenrt.rhythm_sum import pack


def tone(f, size=132352):
    t = torch.arange(size, dtype=torch.float64)
    x = torch.sin(2*math.pi*f*t/44100.).float()
    return torch.stack((x, -.65*x))[None]


def baseline(x, b):
    return pack(x, x * .1, b, x * -.2)


@pytest.mark.parametrize("hz", [0., 35., 83., 235., 246., 250., 253., 261., 380., 1460., 10500., 22049.])
def test_power_agrees_with_full_complex_numpy(hz):
    x = tone(hz)
    power = np.zeros(8192)
    padded = np.pad(x[0].numpy(), ((0,0),(4096,4096)))
    window = np.hanning(8193)[:-1]
    for start in range(0, 132352, 4096):
        bins = np.fft.fft(padded[:,start:start+8192]*window, axis=-1)
        power += np.square(np.abs(bins)).sum(0)
    mask = np.abs(np.fft.fftfreq(8192, 1./44100)) < 250.
    expected = power[mask].sum()/power.sum() if power.sum() else 1.
    assert rule.FIRST_HIGH == 47
    assert rule.spectrum(x).item() == pytest.approx(expected, abs=1.e-12)


@pytest.mark.parametrize("at", [0, 2048, 4095, 4096, 10240, 131072, 132351])
def test_edge_impulses_do_not_disappear(at):
    x = torch.zeros(1, 2, 132352)
    x[0, 1, at] = .3
    assert rule.spectrum(x).item() == pytest.approx(93/8192., abs=1.e-12)


def test_threshold_inclusivity_and_input_level():
    energy = torch.tensor([0., 2.64703, 2.647041, rule.MIN_ENERGY, 10., 10.], dtype=torch.float64)
    dry = torch.tensor([.1, .499, .50, .499, .5, .1], dtype=torch.float64)
    bass = torch.tensor([.1, .499, .01, .2, .6, .5], dtype=torch.float64)
    a = rule.decisions(energy, dry, bass)
    assert a["both"].tolist() == [False, False, False, True, False, False]
    assert a["dry"].tolist() == [False, False, False, True, False, True]
    assert a["estimate"].tolist() == [False, False, True, True, False, False]
    assert torch.equal(a["strong"], a["both"])
    assert torch.equal(a["flat_dry"], a["dry"])


@pytest.mark.parametrize("bad", [-.1, 1.01, float("nan"),float("inf")])
def test_invalid_power_fraction_fails(bad):
    z = torch.ones(4,dtype=torch.float64)
    with pytest.raises(ValueError):
        rule.decisions(z, z, z*bad)


@pytest.mark.parametrize("dry_hz", [65., 3400.])
@pytest.mark.parametrize("estimated_hz", [80., 1490.])
@pytest.mark.parametrize("arm", rule.ARMS)
def test_each_competing_rule_uses_only_its_own_inputs(dry_hz, estimated_hz, arm):
    x, b = tone(dry_hz), tone(estimated_hz)
    before = baseline(x, b)
    dx, bx, flags = rule.describe(x, before)
    dry_high, bass_high = dry_hz > 250., estimated_hz > 250.
    assert (dx.item() < .5) == dry_high and (bx.item() < .5) == bass_high
    selected = {"both":dry_high and bass_high, "strong":dry_high and bass_high, "estimate":bass_high,
                "flat_dry":dry_high, "dry":dry_high}[arm]
    assert flags[arm].item() == selected
    y = rule.transfer(x, before, flags[arm], arm)
    assert torch.equal(y[:,(0,2)], before[:,(0,2)])
    assert torch.equal(y[:,3], x - ((y[:,0] + y[:,1]) + y[:,2]))
    if not selected:
        assert torch.equal(y, before)
    else:
        gain = .25 if arm == "strong" else .5
        assert torch.equal(y[:,1,:,512:-512], b[:,:,512:-512]*gain)
        if arm != "flat_dry":
            assert torch.equal(y[:,1,:,[0,-1]], b[:,:,[0,-1]])
        else:
            assert torch.equal(y[:,1], b*.5)


@pytest.mark.parametrize("n", [128, 132351, 132352, 132353, 264704, 265055])
def test_partial_block_and_copy_case(n):
    x = tone(4000., n)
    original = pack(x, x*0., x, x*0.)
    corrected = rule.apply_blocks(x, original)
    count = n // 132352
    assert torch.equal(corrected[..., count*132352:], original[..., count*132352:])
    for k in range(count):
        interior = slice(k*132352 + 512, (k+1)*132352 - 512)
        assert torch.equal(corrected[:,1,:,interior], .5*x[...,interior])
        assert torch.equal(corrected[:,3,:,interior], .5*x[...,interior])
    if n >= 132352:
        assert not torch.equal(original,corrected)


def test_silence_and_batch_independence():
    x = torch.cat([tone(1000.), tone(100.), tone(60.)*0., tone(1000.)*.00001],0)
    b = torch.cat([tone(80.)*0., tone(900.), tone(1000.), tone(1000.)],0)
    y = baseline(x, b)
    dx, bx, masks = rule.describe(x, y)
    assert dx[2] == bx[0] == 1.
    assert not masks["both"].any()
    for arm in rule.ARMS:
        all_at_once = rule.apply_blocks(x, y, arm)
        singly = torch.cat([rule.apply_blocks(x[i:i+1], y[i:i+1], arm) for i in range(4)])
        assert torch.equal(all_at_once, singly)


@pytest.mark.parametrize("field", ["input", "precision", "channels", "invalid_estimates", "partial", "arm"])
def test_reject_invalid_waveforms(field):
    x = tone(400.)
    y = baseline(x,x)
    if field == "input":
        x[...,0] = float("nan")
    if field == "precision":
        x = x.double()
    if field == "channels":
        x = x[:,:1]
    if field == "invalid_estimates":
        y[:,3] += .01
    if field == "partial":
        x, y = x[..., :-1], y[..., :-1]
    with pytest.raises(ValueError):
        if field == "arm":
            rule.apply_blocks(x, y, "invalid")
        else:
            rule.describe(x, y)
