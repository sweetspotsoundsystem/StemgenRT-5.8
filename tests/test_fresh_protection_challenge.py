import numpy as np
import pytest

from stemgenrt import fresh_protection_challenge as challenge


def fixture():
    rng=np.random.default_rng(161)
    dry=rng.normal(0,.1,size=(2,65722)).astype(np.float32)
    d,b,v=np.stack((.2*dry,.3*dry,.1*dry))
    y=np.stack((d,b,v,dry-((d+b)+v)))
    return dry,y


def test_check_both_block_durations_through_the_last_sample():
    mix, before = fixture()
    for n, expected in ((65536,16), (1024,520)):
        assert challenge.certified(mix,before,before,n)==expected
        after=before.copy()
        after[0,0,-1]=3
        with pytest.raises(ArithmeticError,match="physical protection bound"):
            challenge.certified(mix,before,after,n)


def test_all_comparisons_use_the_cuda_reference_and_exact_returned_stems():
    mix, value=fixture()
    ref={name:value.copy() for name in challenge.ARMS}
    native={name:v.copy() for name,v in ref.items()}
    native["short"][0,0,33]+=0.001
    result=challenge.compare(native,ref)
    assert [result[k]["outside"] for k in challenge.ARMS]==[0,0,0,1]
    ordinary=challenge.measurements(mix,value.astype(np.float64),ref,{})
    assert ordinary["frames"]==len(mix.T)
    assert all(record["errors"]==[0.0]*4 for record in ordinary["arms"].values())
    with pytest.raises(ArithmeticError,match="mixture residual"):
        challenge.measurements(mix,value.astype(np.float64),native,{})
