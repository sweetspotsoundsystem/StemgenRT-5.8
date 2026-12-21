"""Physical bounds, endpoint alignment and fallback tests for the offline two-window rule."""
import math
import numpy as np
import pytest
import torch

from stemgenrt import mixed_window_protection as rule
from stemgenrt import fresh_protection_challenge as check


def close(mix, heads):
    d,b,v = heads
    return torch.cat((heads, (mix-((d+b)+v)).unsqueeze(0)))


def estimates(n, seed=9, scale=.1):
    generator = torch.Generator().manual_seed(seed)
    def noise(shape):
        return scale * torch.randn(*shape, generator=generator)
    mix = noise((2,n))
    first = noise((3,2,n))
    short = close(mix, .6*first + .1*mix)
    long = close(mix, .25*first + .1875*mix)
    return mix, close(mix,first), long, short


def real_projections(n, seed=817):
    mix,base,_,_ = estimates(n,seed)
    rng = torch.Generator().manual_seed(seed+10)
    first = base[:3] + torch.randn(*base[:3].shape,generator=rng)*.015
    raw = close(mix, first)
    long,_ = rule.bounds.protect(mix, base, raw, block_samples=rule.LONG)
    short,_ = rule.short_rule.protect(mix, base, raw)
    return mix,base,long,short


def verify(result, stats, mix, base, short):
    n = mix.shape[-1]
    assert result.dtype == torch.float32 and result.shape == (4,2,n)
    assert torch.isfinite(result).all()
    assert torch.equal(result, close(mix,result[:3]))
    regions = math.ceil(n/65536)
    blocks = math.ceil(n/1024)
    assert stats["regions"] == regions and stats["short_blocks"] == blocks
    assert stats["violations"] == 0 and stats["global_inequalities"] == regions*8
    assert stats["rhythm_inequalities"] == blocks*2
    assert stats["changed_regions"]+stats["rounded_fallbacks"] <= regions
    assert check.certified(mix.numpy(),base.numpy(),result.numpy(),65536) == regions*8
    for start in range(0,n,65536):
        for k in (start,min(start+65536,n)-1):
            assert torch.equal(result[...,k],short[...,k])
    for start in range(0,n,1024):
        idx = slice(start,start+1024)
        out = np.square(result[:2,...,idx].numpy(), dtype=np.float64).sum((1,2))
        allowed = np.square(short[:2,...,idx].numpy(), dtype=np.float64).sum((1,2))
        assert np.all(out <= allowed + 1e-14*allowed)


@pytest.mark.parametrize("length", [1,2,3,5,7,63,67,1023,1024,1025,2137,65536,65537,66563])
def test_controls_through_real_partial_tail(length):
    mix, base, long, short = real_projections(length)
    before = [x.clone() for x in (mix,base,long,short)]
    out, stats = rule.protect(mix,base,long,short)
    verify(out,stats,mix,base,short)
    assert all(torch.equal(a,b) for a,b in zip(before,(mix,base,long,short),strict=True))
    if length == 65536:
        assert stats["changed_regions"] == 1 and stats["rounded_fallbacks"] == 0


@pytest.mark.parametrize("power", [0.,1e-12,.05,1.,3.])
def test_short_is_a_fixed_point_and_silent_limits_are_finite(power):
    mix = torch.full((2,4261),power)
    ref = close(mix,torch.stack((mix,torch.zeros_like(mix),torch.zeros_like(mix))))
    out, stats = rule.protect(mix,ref,ref,ref)
    assert torch.equal(out,ref) and not stats["changed_regions"]
    verify(out,stats,mix,ref,ref)


@pytest.mark.parametrize("arm", [0,1])
def test_tighter_local_mute_limit_is_real_even_when_global_energy_falls(arm):
    n = 3072
    mix = torch.zeros(2,n)
    x = torch.zeros(3,2,n)
    x[arm,:,:] = 1.
    y = x.clone()
    y[arm,:,1024:2048] = 0.
    z = x.clone() * .55
    base,short,long = [close(mix, a) for a in (x,y,z)]
    assert rule._limits(mix,base,short,long)[0] and not rule._limits(mix,base,short,long)[1]
    out,stats = rule.protect(mix,base,long,short)
    verify(out,stats,mix,base,short)
    assert not torch.count_nonzero(out[arm,:,1024:2048])
    assert stats["changed_regions"] == 1


def test_fallback_on_invalid_rounding_is_for_the_entire_region(monkeypatch):
    mix,base,long,short = estimates(4096)
    def invalid(*_):
        x = long.clone()
        x[1,:,-1] = 10.
        return close(mix,x[:3])
    monkeypatch.setattr(rule,"_candidate",invalid)
    out,stats = rule.protect(mix,base,long,short)
    assert torch.equal(out,short)
    assert stats["rounded_fallbacks"] == 1 and stats["changed_regions"] == 0
    verify(out,stats,mix,base,short)


@pytest.mark.parametrize("index", [0,1,2,3])
@pytest.mark.parametrize("error", ["dtype","nan","shape"])
def test_reject_invalid_inputs(index,error):
    args = list(estimates(2112))
    if error == "dtype":
        args[index] = args[index].double()
    elif error == "nan":
        args[index][..., -1] = torch.nan
    else:
        args[index] = args[index][1:]
    with pytest.raises(ValueError):
        rule.protect(*args)


@pytest.mark.parametrize("index", [1,2,3])
def test_reject_a_different_mixture_residual(index):
    args = list(estimates(99))
    args[index][3,0,0] += .0001
    with pytest.raises(ValueError, match="residual"):
        rule.protect(*args)


@pytest.mark.parametrize("index", [2,3])
def test_require_valid_short_and_long_inputs(index):
    args = list(estimates(1025))
    x = args[index][:3].clone()
    x[0,1,-1] = 30.
    args[index] = close(args[0],x)
    with pytest.raises(ArithmeticError,match="original bound"):
        rule.protect(*args)


def test_maximum_step_is_the_last_point_satisfying_both_long_balls():
    g = torch.Generator().manual_seed(215)
    base = torch.randn(4,2,2024,dtype=torch.float64,generator=g)
    dry = torch.randn(2,2024,dtype=torch.float64,generator=g)
    anchor = base*.72 + dry*.17
    step = 2.*torch.randn(4,2,2024,dtype=torch.float64,generator=g)
    t = float(rule._maximum_step(base,anchor,step,dry))
    assert 0 < t < 1
    def ok(amount):
        return all((rule._energy(anchor+step*amount-x) <= rule._energy(base-x)).all() for x in (0.,dry))
    assert ok(t-1e-9) and not ok(t+1e-9)
    assert float(rule._maximum_step(base,base,torch.zeros_like(base),dry)) == 1.


def test_near_silent_stereo_inputs_survive_full_projection():
    mix,base,long,short = estimates(5120,scale=1e-19)
    out,stats = rule.protect(mix,base,long,short)
    verify(out,stats,mix,base,short)


def test_batched_tiles_round_trip_without_crossing_channel_or_stem_axes():
    x = torch.arange(4*2*3072).reshape(4,2,-1)
    blocks = rule._tiles(x)
    assert blocks.shape == (4,3,2,1024)
    assert torch.equal(blocks[1,2,1],x[1,1,2048:])
    assert torch.equal(rule._untile(blocks),x)


def project_samples(delta, offsets, budgets, local_limit):
    """Independent, full-width reference for the Gram implementation."""
    local = rule._tiles(offsets[0][:2])
    energy = rule._energy(local)
    carry = torch.zeros_like(delta[:1])
    global_carry = [torch.zeros_like(delta) for _ in offsets]
    local_carry = torch.zeros_like(local)
    for _ in range(rule.CYCLES):
        x = delta + carry
        carry = x.mean(0, keepdim=True)
        delta = x - carry
        for j in range(2):
            x = delta + global_carry[j]
            delta = rule.bounds._ball(x, offsets[j], budgets[j])
            global_carry[j] = x - delta
        x = rule._tiles(delta[:2]) + local_carry
        projected = rule.bounds._ball(x, local, local_limit)
        local_carry = x - projected
        # Exact zeros avoid cancellation for a source with zero short energy.
        delta = torch.cat((rule._untile(torch.where(energy > 0, projected, 0.)), delta[2:]), dim=0)
    return delta


@pytest.mark.parametrize("length", [1024,3072,8192])
@pytest.mark.parametrize("correlated", [True,False])
def test_local_spans_match_direct_stereo_projection(length, correlated):
    mix,base,long,short = estimates(length)
    if correlated:
        long = close(mix, .9*short[:3] + .02*mix)
    # Drive the local contraction even when the coarse proposal is inside.
    long = long.clone()
    long[0,:,:257] *= 4.
    long = close(mix,long[:3])
    fast = rule._candidate(mix,base,long,short,length)
    from unittest.mock import patch
    with patch.object(rule, "_project", project_samples):
        direct = rule._candidate(mix,base,long,short,length)
    torch.testing.assert_close(fast,direct,rtol=1e-6,atol=1e-7)


def test_full_region_span_matches_projection_on_true_controls():
    mix,base,long,short = real_projections(rule.LONG)
    fast,stats = rule.protect(mix,base,long,short)
    from unittest.mock import patch
    with patch.object(rule, "_project", project_samples):
        direct,evidence = rule.protect(mix,base,long,short)
    assert stats==evidence and stats["changed_regions"]>0
    torch.testing.assert_close(fast,direct,rtol=1e-6,atol=1e-7)


def test_public_playback_uses_four_aligned_calls_and_keeps_stereo_shape():
    rng = np.random.default_rng(471)
    mix = rng.normal(0,.1,(2,4099)).astype(np.float32)
    calls = []
    def separator(x):
        calls.append(x.copy())
        d = .45*x
        b = .12*np.roll(x,2,axis=1)
        v = .2*np.roll(x,1,axis=1)
        return np.stack((d,b,v,x-((d+b)+v)))
    y = rule.render_fitted(mix,separator,np.full((3,3),.25))
    n = mix.shape[1]
    assert [x.shape[-1] for x in calls] == [n,n+43,n+85,n]
    np.testing.assert_array_equal(calls[-1],mix[:,::-1])
    assert y.shape == (4,2,n) and y.dtype == np.float32
    np.testing.assert_array_equal(y[3],mix-((y[0]+y[1])+y[2]))


@pytest.mark.parametrize("mode",["silent","solo"])
def test_fixed_vocal_does_not_discard_safe_rhythm_changes(mode):
    mix,base,long,short = estimates(3072)
    for x in (base,long,short):
        x[2] = mix if mode == "solo" else 0.
        x[3] = mix-((x[0]+x[1])+x[2])
    result,proof = rule.protect(mix,base,long,short)
    assert proof["changed_regions"] == 1
    assert torch.equal(result[2],short[2])
    verify(result,proof,mix,base,short)
