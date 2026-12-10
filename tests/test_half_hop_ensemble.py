import numpy as np

from stemgenrt import half_hop_ensemble as study, vocal_consensus_oracle as clips


def test_opposite_sample_origins_cancel_odd_phase_error_with_two_model_calls():
    wave=np.random.default_rng(77).normal(0,.1,(2,1003)).astype(np.float32)
    calls=[]
    def render(x):
        calls.append(x.shape[-1])
        t=np.arange(x.shape[-1],dtype=np.float64)
        error=(.05*np.sin(2*np.pi*t/128.)).astype(np.float32)
        d,b,v=.16*x+error,.12*x,.4*x-error
        return np.stack((d,b,v,x-((d+b)+v)))
    expected=study.views(wave,render,compare_released=False)
    assert calls==[1003,1067]
    np.testing.assert_allclose(expected["two_pass"][0],.16*wave,rtol=0,atol=1e-8)
    np.testing.assert_allclose(expected["two_pass"][2],.4*wave,rtol=0,atol=1e-8)
    d,b,v,o=expected["two_pass"]
    np.testing.assert_array_equal(o,wave-((d+b)+v))
    calls.clear()
    compared=study.views(wave,render)
    assert calls==[1003,1046,1088,1067]
    np.testing.assert_array_equal(expected["two_pass"],compared["two_pass"])


def test_optional_single_excerpt_preserves_two_excerpt_enrollment_for_existing_callers():
    songs=[dict(root="a",artist="short",id="short",frames=256),dict(root="a",artist="long",id="long",frames=1024)]
    old,excluded=clips.fresh_panel(songs,{},73,256)
    new,missing=clips.fresh_panel(songs,{},73,256,allow_single=True)
    assert [r for r in new if r["artist"]=="long"]==old
    assert [r["artist"] for r in new].count("short")==1
    assert [r["artist"] for r in excluded]==["short"] and not missing
