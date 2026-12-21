import pytest
import torch
from stemgenrt import bandwise_drum_blend as blend


def test_features_sum_to_the_original_difference_and_carry_the_prior_audio():
    g=torch.Generator().manual_seed(52)
    b,d,delta=[torch.randn(1,2,8192,generator=g)*.09 for _ in range(3)]
    gate=torch.rand(1,8192,generator=g)
    full,_=blend.design(b,d,delta,gate)
    torch.testing.assert_close(full.sum(2),delta*gate[:,None],atol=1e-6,rtol=1e-5)
    first,state=blend.design(b[...,:3328],d[...,:3328],delta[...,:3328],gate[...,:3328])
    last,_=blend.design(b[...,3328:],d[...,3328:],delta[...,3328:],gate[...,3328:],state)
    torch.testing.assert_close(torch.cat((first,last),-1),full,atol=1e-6,rtol=2e-5)
    zeros,_=blend.design(b,d,delta,gate*0)
    assert zeros.count_nonzero()==0
    with pytest.raises(ValueError):blend.solve(torch.eye(40,dtype=torch.float64),torch.zeros(40,dtype=torch.float64),.53)
