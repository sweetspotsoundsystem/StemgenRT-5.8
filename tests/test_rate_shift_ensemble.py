import numpy as np
import pytest

from stemgenrt.rate_shift_ensemble import RATES, change_rate, offline_views


def first_stem(wave):
    zero = np.zeros_like(wave)
    return np.stack((wave, zero, zero, wave - ((wave + zero) + zero)))


@pytest.mark.parametrize("frames", [1, 129, 4099])
def test_rate_roundtrip_does_not_filter_an_identity_separator(frames):
    wave = np.random.default_rng(frames).uniform(-.9, .9, (2, frames)).astype(np.float32)
    lengths = []
    def record(x):
        lengths.append(x.shape[-1])
        return first_stem(x)
    result = offline_views(wave, record)
    assert lengths == [frames, *((frames*a+b-1)//b for a,b in RATES), frames+43, frames+85]
    for stems in result.values():
        np.testing.assert_array_equal(stems, first_stem(wave))


def test_rate_grid_impulse_alignment_and_passband():
    n = 24001
    t = np.arange(n)
    wave = np.stack((np.cos(2*np.pi*t/29), (t == 12000).astype(float))).astype(np.float32)
    for a,b in RATES:
        roundtrip = change_rate(change_rate(wave, a, b), b, a)[:, :n]
        assert np.argmax(roundtrip[1]) == 12000
        np.testing.assert_allclose(roundtrip[0, 128:-128], wave[0, 128:-128], atol=8e-5)


def test_both_transforms_preserve_physical_other_and_use_independent_origins():
    n = 4201
    wave = np.random.default_rng(8).normal(0., .1, (2, n)).astype(np.float32)
    def separator(x):
        drums = x * (np.arange(x.shape[-1]) % 128 < 64)
        bass = np.roll(x, 1, axis=-1) * np.float32(.125)
        voice = x * np.float32(-.1)
        return np.stack((drums, bass, voice, x - ((drums + bass) + voice)))
    results = offline_views(wave, separator)
    for k in ("offset", "rate"):
        d,b,v,o = results[k]
        np.testing.assert_array_equal(o, wave - ((d + b) + v))
        assert np.linalg.norm(d - results["original"][0]) > .1
    with pytest.raises(ValueError, match="residual"):
        offline_views(wave, lambda x: np.zeros((4,*x.shape), np.float32))

def test_pilot_requires_both_domains_and_compares_with_equal_cost_offset():
    from stemgenrt import rate_shift_screen as screen

    def cases(studio_scale):
        rows = []
        for root in ("commercial_training", "moisesdb_train"):
            for i in range(21):
                for _ in range(2):
                    factor = studio_scale if root == "moisesdb_train" else .93
                    errors = {"original":[1.]*4, "rate":[factor]*4, "offset":[.96]*4}
                    r = {"mix_energy":2., "target_energy":[1.]*4, "errors":errors}
                    source = "musdb18hq_train" if root == "moisesdb_train" and i % 2 else root
                    rows.append({"item":{"artist":str(i),"root":source},
                                 "views":{"natural":r,"vocal_solo":r,"vocal_absent":r}})
        return rows
    _, domains, criteria = screen.summarize(cases(.93))
    assert criteria["screen"]["candidate_for_full_songs"] and domains["screen"]["selected_for_full_songs"] == "rate"
    _, domains, _ = screen.summarize(cases(1.01))
    assert domains["screen"]["eligible"] == ["offset"] and domains["screen"]["selected_for_full_songs"] == "offset"
