import pytest
import torch
from stemgenrt import bounded_readout as method
from stemgenrt.bounded_readout_evaluation import excess


def test_haar_roundtrip_and_identity_of_both_readout_shapes():
    torch.manual_seed(72);x=torch.randn(5,3,2,512)
    blocks=x.unflatten(-1,(-1,128))
    torch.testing.assert_close(method.inverse(method.haar(blocks)),blocks,rtol=2e-6,atol=2e-6)
    for arm,size in (("shared",4),("subband",32)):
        m=method.BoundedReadout(arm)
        assert m.coefficients.numel()==size
        result=m(*x[:4]);assert torch.equal(result[0],x[2]) and torch.equal(result[1],x[3])


def test_nonzero_readout_preserves_source_budgets_boundaries_and_streaming_chunks():
    torch.manual_seed(75);mix,drum,bass,voice=torch.randn(4,3,2,640)
    m=method.BoundedReadout("subband").requires_grad_(False)
    m.coefficients.uniform_(-1.,1.)
    for base in ((bass,voice),(mix,voice),(bass,torch.zeros_like(mix))):
        result=m(mix,drum,*base);assert excess(mix,base,result)<2e-6
        pieces=[m(mix[...,i:i+128],drum[...,i:i+128],*(v[...,i:i+128] for v in base)) for i in range(0,640,128)]
        for i in range(2):torch.testing.assert_close(torch.cat([v[i] for v in pieces],-1),result[i],rtol=1e-6,atol=1e-7)
    assert torch.equal(m(mix,drum,mix,voice)[0],mix)
    assert not torch.count_nonzero(m(mix,drum,bass,torch.zeros_like(mix))[1])


def test_experimental_optimizer_refuses_cpu():
    from stemgenrt.bounded_readout_training import students
    with pytest.raises(ValueError,match="requires CUDA"):students(torch.device("cpu"))
