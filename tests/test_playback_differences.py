"""Numerical error locations, shared thresholds and bounded local capture."""
import math
import numpy as np
import pytest

from stemgenrt import playback_differences as diff


def wave(n):
    return np.random.default_rng(n).uniform(-.5,.5,(2,n)).astype("f")


@pytest.mark.parametrize("n", [1,2,127,128,129,1023,1024,1025,32767,32768,32769,66667])
def test_sample_locations(n):
    ref=wave(n)
    host=ref.copy()
    host[1,-1]+=.01
    host[0,:min(n,20)]+=.001
    if n>2:
        host[1,n//2]+=.00005
    row=diff.stereo(host,ref)
    errors=np.abs(host.astype("d")-ref)
    ratios=errors/(.00002+.0002*np.abs(ref.astype("d")))
    hit=ratios>1
    times=np.flatnonzero(hit.any(axis=0))
    assert row["first"]==times.min() and row["last"]==times.max()
    assert row["peak_frame"]==n-1 and row["peak_channel"]==1
    assert row["peak"]==errors.max() and row["ratio"]==ratios.max()
    assert row["rms"]==pytest.approx(np.mean(errors**2)**.5)
    assert row["outside"]==hit.sum() and row["channels"]==hit.sum(1).tolist()
    assert row["samples"]==2*n and row["frames"]==n
    hops=np.unique(times//128)
    assert row["hops"]==len(hops)
    assert row["hop_runs"]==1+int(np.sum(np.diff(hops)>1))
    assert row["blocks"]==len(set(times//1024))
    expected=[(i,int(hit[:,i:i+1024].sum())) for i in range(0,n,1024) if hit[:,i:i+1024].any()]
    assert diff.select_regions(host,ref)==sorted(expected,key=lambda z:(-z[1],z[0]))


def test_aligned_exact_stereo():
    y=wave(999)
    row=diff.stereo(y,y)
    assert row["outside"]==row["hop_runs"]==row["blocks"]==row["hops"]==0
    assert row["dense"]==[] and row["peak"]==row["ratio"]==row["rms"]==0.
    assert row["first"] is row["last"] is row["peak_frame"] is row["peak_channel"] is None
    assert diff.select_regions(y,y)==[]


def test_four_stems_and_copy_counts():
    y=np.repeat(wave(51)[None],4,0)
    x=y.copy()
    x[3,0,8:11]+=.01
    x[0,0,9:10]+=.018
    row=diff.stems(x,y)
    assert row["samples"]==8*51 and row["outside"]==4
    assert [k["outside"] for k in row["stems"].values()]==[1,0,0,3]
    assert row["peak"]==row["stems"]["drums"]["peak"]
    assert diff.select_regions(x,y)==[(0,4)]


@pytest.mark.parametrize("n",[1024,1025,32768,32769,60000])
def test_region_order_and_limit(n):
    full=np.zeros((4,2,n),"f")
    modified=full.copy()
    modified[1,1,::1024]=1
    modified[3,0,-1]=1
    assert len(diff.select_regions(modified,full,1))==1
    largest=diff.select_regions(modified,full,64)
    assert largest[0]==((n-1)//1024*1024,2)
    assert largest[1:]==[(t,1) for t in range(0,n-1024,1024)]
    assert diff.select_regions(modified,full)==largest[:16]


@pytest.mark.parametrize("n",[31,128,1317,32769])
def test_same_limit_and_actual_overlap(n):
    rng=np.random.default_rng(500+n)
    gg=wave(n)
    arrays=[(gg+rng.normal(0,6.e-5,(2,n))).astype("f") for _ in range(3)]+[gg]
    r=diff.crossover(*arrays)
    hh,hg,gh,gg=map(lambda x:x.astype("d"),arrays)
    fence=2.e-5+2.e-4*np.abs(gg)
    original=np.abs(hh-gg)>fence
    for k,change in zip(diff.CONTRASTS,(hh-gg,hh-gh,hg-gg,hh-hg,gh-gg),strict=True):
        bad=np.abs(change)>fence
        assert r[k]["samples"]==2*n
        assert r[k]["peak"]==np.abs(change).max()
        assert r[k]["rms"]==pytest.approx(np.mean(change**2)**.5)
        assert r[k]["outside"]==bad.sum()
        assert r[k]["retained"]==(bad&original).sum()
        assert r[k]["added"]==(bad&~original).sum()


@pytest.mark.parametrize("input_only",[True,False])
def test_pure_factors(input_only):
    x=wave(128)
    y=x+np.float32(.001)
    result=diff.crossover(x,x,y,y) if input_only else diff.crossover(x,y,x,y)
    assert result["actual"]["outside"]==256
    for k in diff.CONTRASTS[1:]:
        assert result[k]["outside"]==(256 if k.startswith("input")==input_only else 0)


def test_known_threshold_depends_on_reference():
    y=np.array([[0.,.4,-1.],[0.,-.4,1.]],"f")
    x=y.copy()
    x[:,0]+=np.float32(.000021)
    x[:,1:]+=np.float32(.00012)
    assert diff.stereo(x,y)["channels"]==[2,2]


@pytest.mark.parametrize("bad", [None,[],np.zeros(3,"f"),np.zeros((2,0),"f"),np.zeros((3,4),"f"),
                                   np.zeros((2,5),"d"),np.full((2,3),np.nan,"f"),np.full((2,3),np.inf,"f")])
def test_invalid(bad):
    with pytest.raises(ValueError):
        diff.stereo(bad,bad)
    with pytest.raises(ValueError):
        diff.crossover(bad,bad,bad,bad)


def test_reject_unmatched_arrays():
    with pytest.raises(ValueError):
        diff.stems(wave(100),wave(100))
    with pytest.raises(ValueError):
        diff.stereo(wave(7),wave(8))
    with pytest.raises(ValueError):
        diff.stereo(wave(10)[None],wave(10)[None])


@pytest.mark.parametrize("limit",[0,-1,65,True,.5])
def test_reject_region_count(limit):
    with pytest.raises(ValueError):
        diff.select_regions(wave(50),wave(50),limit)


def test_region_padding_and_independence():
    x=wave(1035)
    y=np.stack([x]*4)
    data=diff.window_set({"mix":x,"system":y},[1024,0])
    assert data["mix"].shape==(2,2,1024)
    assert data["system"].shape==(2,4,2,1024)
    np.testing.assert_array_equal(data["mix"][0,:,:11],x[:,1024:])
    np.testing.assert_array_equal(data["system"][1],y[:,:,:1024])
    assert not data["system"][0,:,:,11:].any()
    x.fill(0.)
    assert data["mix"][0].any()


@pytest.mark.parametrize("indices", [[],[1],[0,0],[-1024],[True],[2048],list(range(0,1024*65,1024))])
def test_bad_region_coordinates(indices):
    with pytest.raises(ValueError):
        diff.window_set({"mix":wave(1500)},indices)
