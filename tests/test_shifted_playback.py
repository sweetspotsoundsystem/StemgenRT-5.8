"""Test host packet validation, both endpoint hashes and all replay gates."""
from io import BytesIO

import numpy as np
import pytest

from stemgenrt import shifted_playback_diagnostic as runner
from stemgenrt import shifted_playback_sources as origin
from stemgenrt import playback_trace_sources as source


def estimates(mix, rng):
    out = {}
    for name,offset in zip(origin.PAYLOAD, origin.swaps.ORIGINS, strict=True):
        n = mix.shape[-1] + offset
        a,b,c = rng.normal(size=(3,2,n)).astype("f")
        full = np.pad(mix,((0,0),(offset,0)))
        y = np.stack((a,b,c,full-((a+b)+c)))
        extras = {k:rng.normal(size=(2,n)).astype("f") for k in source.INTERNAL}
        out[name] = origin.pack(y, extras, offset)
        np.testing.assert_array_equal(out[name][4:], np.stack(list(extras.values()))[...,offset:])
    return out


def fixture(n):
    rng = np.random.default_rng(n)
    mix = rng.normal(size=(2,n)).astype("f")
    host, gpu = [estimates(mix,rng) for _ in range(2)]
    protocol = dict(frames=n, native_sha256={}, comparison={})
    signed = dict(hashes={})
    for kind in ("original","released"):
        left, right = [
            v["start_0"][:4] if kind=="original" else origin.swaps.reconstruct(mix, [x[:4] for x in v.values()])
            for v in (host,gpu)
        ]
        protocol["native_sha256"][kind] = origin.native.stereo(left)
        comp = runner.delta.stems(left, right)
        protocol["comparison"][kind] = {k:comp[k] for k in ("samples","peak","outside")}
        signed["hashes"][kind] = runner.diagnostic.channel_hashes(right)
    return mix,host,gpu,right,protocol,signed


@pytest.mark.parametrize("n",[1,2,42,43,44,84,85,86,127,128,129,1023,1024,1025,32767,32768,32769])
def test_endpoints_and_transport(n):
    args = fixture(n)
    host = args[1]
    packet = BytesIO()
    for v in host.values():
        origin.native.write_audio(packet,v)
    header = origin.manifest(n, host)
    assert packet.tell()==origin.nbytes(n)==header["bytes"]==192*n
    packet.seek(0)
    rendered = origin.receive(packet, header)
    assert not packet.read()
    for k,v in rendered.items():
        assert v.tobytes() == host[k].tobytes()
    row = runner.calculate(*args)
    assert row["host"]==header
    assert row["totals"][0]["outside"]==args[4]["comparison"]["released"]["outside"]
    assert row["totals"][7]["outside"]==row["totals"][7]["introduced"]==0
    for item in row["totals"]:
        assert item["outside"]==item["retained"]+item["introduced"]
        assert item["retained"]+item["corrected"]==row["totals"][0]["outside"]


@pytest.mark.parametrize("edit",["host_original","host_released","gpu_original","gpu_released",
                                  "truncated","scrambled","shifted","wrong_length","missing","nan","payload",
                                  "original_count","released_count","released_peak","unequal_control","short_frame"])
def test_reject_unmatched_replays(edit):
    args = fixture(131)
    mix,host,gpu,released,record,signed = args
    header = origin.manifest(131, host)
    data = b"".join(y.tobytes() for y in host.values())
    if edit=="host_original":record["native_sha256"]["original"]["vocals"]="invalid"
    elif edit=="host_released":record["native_sha256"]["released"]["other"]="invalid"
    elif edit=="gpu_original":signed["hashes"]["original"][1][1]="invalid"
    elif edit=="gpu_released":signed["hashes"]["released"][0][0]="invalid"
    elif edit=="truncated":data=data[:-1]
    elif edit=="scrambled":data=data[:37]+bytes([data[37]^4])+data[38:]
    elif edit=="shifted":data=data[4:]+data[:4]
    elif edit=="wrong_length":header["bytes"]+=4
    elif edit=="missing":header["signals"].pop("start_85")
    elif edit=="nan":gpu["start_43"][5,0,1]=float("nan")
    elif edit=="payload":header["signals"]["start_43"]="invalid"
    elif edit=="original_count":record["comparison"]["original"]["outside"]-=1
    elif edit=="released_count":record["comparison"]["released"]["outside"]+=1
    elif edit=="released_peak":record["comparison"]["released"]["peak"]+=.00001
    elif edit=="unequal_control":
        released[1,1,0]+=3.
        signed["hashes"]["released"]=runner.diagnostic.channel_hashes(released)
    else:record["frames"]-=1
    with pytest.raises((ArithmeticError,ValueError,EOFError)):
        origin.receive(BytesIO(data),header)
        runner.calculate(*args)


@pytest.mark.parametrize("n",[0,-1,3.0,None,True,"10"])
def test_fail_invalid_size(n):
    with pytest.raises(ValueError):
        origin.nbytes(n)


@pytest.mark.parametrize("change",["wrong_shape","missing","non_finite","extra","offset","negative","skip_all","dtype"])
def test_pack_checks(change):
    x=np.zeros((4,2,85),"f")
    extras={k:np.zeros((2,85),"f") for k in source.INTERNAL}
    skip=43
    if change=="wrong_shape":extras["first_bass"]=x[1,...,1:]
    elif change=="missing":extras.pop("first_vocals")
    elif change=="non_finite":extras["first_bass"][0,10]=float("inf")
    elif change=="extra":extras["accidental"]=x[1]
    elif change=="offset":skip=41
    elif change=="negative":skip=-1
    elif change=="skip_all":skip=85
    else:x=x.astype("d")
    with pytest.raises(ValueError):
        origin.pack(x, extras, skip)


@pytest.mark.parametrize("change",["ok","missing","swapped","wrong_ordinal","updated","fit","cpu","residual","less","outside","peak"])
def test_summary_selects_known_cases(change):
    rows=[]
    for i,(name,kind) in enumerate(origin.CASES):
        rows.append(dict(index=i,panel=name,kind=kind,exact_residual=True,device="cuda:0",
                         optimizer_updates=0,analytic_fits=0,frames=129,
                         origins=dict(start_0=dict(stems=dict(outside=0))),
                         totals=[dict(peak=0.,outside=0) for _ in range(8)]))
    if change=="ok":
        assert runner.summarize(rows)["samples"]==2064
        return
    if change=="missing":rows.pop()
    elif change=="swapped":rows.reverse()
    elif change=="wrong_ordinal":rows[1]["index"]=0
    elif change=="updated":rows[0]["optimizer_updates"]=1
    elif change=="fit":rows[0]["analytic_fits"]=1
    elif change=="cpu":rows[0]["device"]="cpu"
    elif change=="residual":rows[1]["exact_residual"]=False
    elif change=="less":rows[1]["totals"].pop()
    elif change=="outside":rows[0]["totals"][7]["outside"]=1
    else:rows[0]["totals"][7]["peak"]=.001
    with pytest.raises(ValueError):
        runner.summarize(rows)
