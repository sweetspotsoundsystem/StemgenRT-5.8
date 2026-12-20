import numpy as np
import pytest

from stemgenrt import kick_memory as km


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    import sys
    ext=".dll" if sys.platform=="win32" else (".dylib" if sys.platform=="darwin" else ".so")
    return km.library(km.build_library(tmp_path_factory.mktemp("kick")/("processor"+ext)))


def hits(strengths,bass_gains):
    n=24576;rate=44100
    d=np.zeros((2,n),np.float32);b=np.zeros_like(d)
    for j,(strength,bleed) in enumerate(zip(strengths,bass_gains)):
        at=128*(8+45*j);t=np.arange(4096)/rate
        drum=strength*(.32*(1-.3*min(1,bleed))*np.sin(2*np.pi*78*t)*np.exp(-26*t)+.13*np.sin(2*np.pi*620*t)*np.exp(-80*t))
        bass=bleed*.35*np.sin(2*np.pi*90*t+.3)*np.exp(-14*t)
        d[:,at:at+len(t)]=drum;b[:,at:at+len(t)]=bass
    return d,b


def test_causal_bank_matches_earlier_clean_hit_and_foreign_control(lib):
    clean,silent=hits([1,1,1],[0,0,0])
    bank=km.KickMemory(lib);out,log=bank.process(clean,silent)
    assert np.count_nonzero(log&64)>=2 and not out.any()
    external=bank.examples();external[:,5::5]*=.4
    d,b=hits([1,.8,.85],[0,.65,.65]);engine=km.KickMemory(lib,external)
    wet,trace=engine.process(d,b)
    assert (trace&64).any() and (trace&2).any() and (trace&4).any() and (trace&8).any()
    assert np.any(abs(wet[0])>1e-5) and np.any(abs(wet[1]-wet[0])>1e-5)
    assert not wet[...,:np.flatnonzero(trace&64)[0]*128].any()
    np.testing.assert_allclose((d+wet)+(b-wet),d[None]+b[None]+np.zeros_like(wet),rtol=0,atol=1e-7)
    bank.close();engine.close()


def test_one_hop_matches_blocks_and_future_changes_do_not_affect_prefix(lib):
    d,b=hits([1,.82,.75],[0,.6,.6]);a=km.KickMemory(lib);g,t=a.process(d,b)
    stream=km.KickMemory(lib);waves=[];bits=[]
    for i in range(0,d.shape[-1],128):
        w,s=stream.process(d[:,i:i+128],b[:,i:i+128]);waves.append(w);bits.append(s)
    np.testing.assert_array_equal(g,np.concatenate(waves,-1));np.testing.assert_array_equal(t,np.concatenate(bits))
    check=km.KickMemory(lib);other=d.copy();other[:,12800:]*=-3
    z,_=check.process(other,b);np.testing.assert_array_equal(z[...,:12800],g[...,:12800])
    check.close();stream.close();a.close()


def test_isolation_empty_bank_and_invalid_geometry(lib):
    e=km.KickMemory(lib);d,b=hits([.8,1],[.7,.6])
    correction,trace=e.process(d,b)
    assert not (trace&64).any() and not correction.any()
    clean,silent=hits([1,1],[0,0]);e.process(clean,silent);copy=e.banks_only()
    w,_=copy.process(np.zeros_like(d),b);assert not w.any()
    with pytest.raises(ValueError):copy.process(d[:,:3],b)
    copy.close()
    with pytest.raises(ValueError):copy.process(d,b)
    with pytest.raises(ValueError):km.KickMemory(lib,np.full((1,km.WIDTH),-1.))
    e.close()


def test_joint_artist_improvement_count_survives_report_serialization():
    import json
    from stemgenrt.kick_memory_report import aggregate

    row = {
        "item": {"root": "example"},
        "song": {
            "frames": 128,
            "signal": [1, 1, 1, 1],
            "errors": {
                "original": [2, 2, 2, 2],
                "same": [1, 1, 2, 2],
                "foreign": [4, 4, 2, 2],
            },
        },
        "probes": [],
    }
    report = aggregate([row], {"scored_samples": 128, "seed": 3})
    stored = json.loads(json.dumps(report, allow_nan=False))
    for comparison, count in (("same_vs_original", 1), ("same_vs_foreign", 1),
                              ("foreign_vs_original", 0)):
        joint = stored[comparison]["bass_drums"]
        assert type(joint["improved_artists"]) is int
        assert joint["improved_artists"] == count
