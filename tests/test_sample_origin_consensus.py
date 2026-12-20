import numpy as np
import pytest

from stemgenrt import rate_shift_ensemble, sample_origin_consensus as audio, sample_origin_screen as study


def separate(w):
    ramp = (np.arange(w.shape[-1], dtype=np.float32) % 128) / 127.
    d = w * ramp
    b = w * .15
    v = w * (.3 - .1 * ramp)
    return np.stack((d,b,v,w-((d+b)+v)))


@pytest.mark.parametrize("frames",[1, 509, 1537, 33025])
def test_aligned_results_use_three_calls_and_reproduce_released_weights(frames):
    mix = np.random.default_rng(17).standard_normal((2,frames), dtype=np.float32)
    calls = []
    def record(w):
        calls.append(w.shape[-1])
        return separate(w)
    result = audio.separated_views(mix, record)
    assert calls == [frames,frames+43,frames+85]
    old = rate_shift_ensemble.offline_views(mix,separate,("offset",))
    for key, value in old.items():
        np.testing.assert_array_equal(value,result[key])
    base = separate(mix)[:3]
    replicas = [base] + [separate(np.pad(mix, ((0,0),(n,0))))[:3,:,n:] for n in (43,85)]
    np.testing.assert_allclose(result["uniform"][:3],np.mean(replicas,axis=0,dtype=np.float64),rtol=8e-8,atol=2e-8)
    for y in result.values():
        np.testing.assert_array_equal(y[3],mix-((y[0]+y[1])+y[2]))


def test_local_inverse_variances_match_direct_centered_waveform_measurements():
    n = 36781
    rng = np.random.default_rng(191)
    replicas = [rng.standard_normal((3,2,n),dtype=np.float32) * e for e in (1.,.35,.7)]
    measured = audio.local_weights(replicas)
    values = []
    for pos in range(0,n+511,512):
        x = [v[...,max(0,pos-1024):min(n,pos+1024)].astype(np.float64) for v in replicas]
        a,b,c = [np.square(x[i]-x[j]).mean(axis=(1,2)) for i,j in ((0,1),(0,2),(1,2))]
        variance = np.stack((a+b-c,a+c-b,b+c-a)) / 2.
        precision = 1./np.maximum(variance,np.maximum(1e-12,(a+b+c)/24.))
        values.append(1./6.+.5*precision/precision.sum(axis=0))
    np.testing.assert_allclose(measured,np.stack(values,axis=-1),rtol=3e-12,atol=1e-14)
    np.testing.assert_allclose(measured.sum(axis=0),1.,atol=2e-15)
    assert np.all((measured>=1./6.) & (measured<=2./3.))
    quiet = np.zeros((3,2,11),dtype=np.float32)
    odd = np.ones_like(quiet)
    w = audio.local_weights([quiet,quiet,odd])
    assert np.all(w[2]<w[0]) and np.all(w[0]==w[1])


def test_one_pass_reference_and_uniform_comparison_must_also_pass():
    def stats(value, low):
        return dict(artists=21, mean=value, ci975=[low,1.])
    table = {k:{m:stats(.020,.002) for m in study.pilot.METRICS} for k in ("adaptive_vs_offset","adaptive_vs_original","adaptive_vs_uniform")}
    assert not study.criteria(table,"adaptive")["absolute"]
    table["adaptive_vs_original"]["four_stems"] = stats(.065,.01)
    assert all(study.criteria(table,"adaptive").values())
    table["adaptive_vs_uniform"]["four_stems"] = stats(.003,-.0001)
    assert not study.criteria(table,"adaptive")["versus_uniform"]
