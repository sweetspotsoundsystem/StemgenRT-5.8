"""Counterfactual replay must use precisely the released float32 average."""
import numpy as np
import pytest

from stemgenrt import origin_interventions as swap
from stemgenrt import rate_shift_ensemble as ensemble


def bank(n, seed):
    rng = np.random.default_rng(seed)
    mix = rng.normal(size=(2,n)).astype("f")
    channels = rng.normal(size=(3,3,2,n)).astype("f")
    def complete(abc):
        a,b,c = abc
        return np.stack([a,b,c,mix - ((a+b)+c)])
    cuda = [complete(row) for row in channels]
    channels += rng.normal(size=channels.shape,scale=3.e-4).astype("f")
    host = [complete(row) for row in channels]
    return mix, host, cuda


def published(mix, views):
    indices = iter(range(3))
    def serve(x):
        index = next(indices)
        pad = (0,43,85)[index]
        assert np.array_equal(x[:,pad:],mix)
        return np.pad(views[index], ((0,0),(0,0),(pad,0)))
    return ensemble.offline_views(mix, serve, modes=("offset",))["offset"]


@pytest.mark.parametrize("n",[1,2,42,43,44,84,85,86,127,128,129,1023,1024,1025,32767,32768,32769,65667])
def test_all_eight_exact(n):
    mix, host, cuda = bank(n, n)
    true = published(mix, cuda)
    assert swap.reconstruct(mix, cuda).tobytes() == true.tobytes()
    summary = swap.paired(mix, host, cuda)
    masks = []
    for k in range(8):
        selected = [(cuda if (k >> j) & 1 else host)[j] for j in range(3)]
        test = published(mix, selected)
        assert swap.reconstruct(mix, selected).tobytes() == test.tobytes()
        difference = np.abs(test.astype("d") - true)
        mask = difference > .00002 + .0002 * np.abs(true.astype("d"))
        masks.append(mask)
        for s, key in enumerate(("drums","bass","vocals","other")):
            entry = summary["replacements"][key]["swaps"][k]
            assert entry == dict(mask=k, cuda_starts=[p for j,p in enumerate([0,43,85]) if k & (1<<j)],
                outside=int(mask[s].sum()), retained=int((masks[0][s] & mask[s]).sum()),
                introduced=int((~masks[0][s] & mask[s]).sum()), corrected=int((masks[0][s] & ~mask[s]).sum()),
                peak=float(difference[s].max()))
    pattern = sum(mask.astype("i") * (2**s) for s,mask in enumerate(masks))
    for j,name in enumerate(("drums","bass","vocals","other")):
        assert summary["replacements"][name]["patterns"] == np.bincount(pattern[j].ravel(), minlength=128).tolist()
    assert summary["comparison"]["outside"] == masks[0].sum()


@pytest.mark.parametrize("origin",range(3))
@pytest.mark.parametrize("role",range(3))
def test_one_failed_view(origin, role):
    mix = np.zeros((2,1025),"f")
    cuda = np.zeros((3,4,2,1025),"f")
    host = cuda.copy()
    host[origin,role,0,1024] = np.float32(1.e-3)
    host[origin,3,0,1024] = -np.float32(1.e-3)
    result = swap.paired(mix,host,cuda)
    assert result["comparison"]["outside"]==2
    for j,(name,details) in enumerate(result["replacements"].items()):
        assert all(row["outside"]==int(j in (role,3) and not row["mask"] & (1<<origin)) for row in details["swaps"])
        if j in (role,3):
            assert details["contribution_peaks"][origin]==float(np.float32(1.e-3))*swap.WEIGHTS[origin]
            assert result["comparison"]["stems"][name]["first"]==1024
        assert details["reconstruction_remainder_peak"]==0


def test_errors_cancel_then_return():
    mix = np.zeros((2,17),"f")
    cuda = np.zeros((3,4,2,17),"f")
    host = cuda.copy()
    host[1,0], host[2,0] = .03125, -.03125
    host[:,3] = -host[:,0]
    result = swap.paired(mix,host,cuda)
    assert result["comparison"]["outside"]==0
    for name in ("drums","other"):
        details = result["replacements"][name]["swaps"]
        assert [x["introduced"] for x in details] == [0,0,34,34,34,34,0,0]


@pytest.mark.parametrize("variant",["extra","short","nan","residual","float64","silent_extra","mono","empty"])
def test_reject_wrong_sources(variant):
    mix,host,cuda = bank(129,0)
    if variant=="extra":cuda.append(host[0])
    elif variant=="short":host[0]=host[0][...,:-1]
    elif variant=="nan":cuda[1][0,0,0]=np.nan
    elif variant=="residual":cuda[2][3,0,-1]+=1.
    elif variant=="float64":host[2]=host[2].astype("d")
    elif variant=="silent_extra":mix=np.pad(mix,((0,0),(0,1)))
    elif variant=="mono":mix=mix[:1]
    else:mix=mix[:,:0]
    with pytest.raises(ValueError):
        swap.paired(mix,host,cuda)


@pytest.mark.parametrize("counts",[[0]*127,[0]*129,[0.]*128,[1]*127+[-1],np.ones((128,1),"i")])
def test_reject_invalid_pattern(counts):
    with pytest.raises(ValueError):
        swap.identities(counts)
