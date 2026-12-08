import pytest
import torch

from stemgenrt import bounded_residual_vocals as bounds, vocal_correction_shrinkage as shrink, vocal_shrinkage_training as fit


def test_activity_advances_one_causal_hop_including_the_partial_tail():
    gen=torch.Generator().manual_seed(6178)
    m=torch.randn(2,2,128*23+31,generator=gen)
    v=torch.randn(m.shape,generator=gen)*.1
    history=torch.zeros(2,2,15,dtype=torch.float64)
    reference,final=shrink.activity(m,v,history)
    parts=[]
    for at in range(0,m.shape[-1],128):
        value,history=shrink.activity(m[...,at:at+128],v[...,at:at+128],history)
        parts.append(value)
    torch.testing.assert_close(reference,torch.cat(parts,-1),rtol=1e-14,atol=1e-15)
    torch.testing.assert_close(final,history,rtol=1e-14,atol=1e-13)
    assert ((reference>=0)&(reference<=1)).all()


def test_post_gain_reproduces_both_endpoints_and_bounds_every_curve():
    gen=torch.Generator().manual_seed(571)
    m=torch.randn(3,2,881,generator=gen);v=torch.randn(m.shape,generator=gen)*.5
    v[0].zero_();v[1]=m[1]
    y=bounds.project(m,v,torch.randn(m.shape,generator=gen),"nearest_waveform",.7)
    ratio,_=shrink.activity(m,v,torch.zeros(3,2,15,dtype=torch.float64))
    values=torch.tensor([(0,0,0),(1,1,1),(.5,.25,.75)],dtype=torch.float64)
    out=shrink.estimate(m,v,y,ratio,values)
    assert torch.equal(out[0],v) and torch.equal(out[1],y) and not torch.equal(out[2,2],v[2])
    for candidate in out:bounds.bound_ratios(m,v,candidate)
    assert len(shrink.grid())==125 and shrink.grid()[0]==(0,0,0)
    with pytest.raises(RuntimeError,match="CUDA"):fit.select([],"constant","cpu")
