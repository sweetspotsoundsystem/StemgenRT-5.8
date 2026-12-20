import pytest
import torch

from stemgenrt import rejected_bass_attribution as model


def test_causal_components_need_preceding_evidence_and_are_bounded_by_rejection():
    rng=torch.Generator().manual_seed(381)
    drums=torch.randn(2,2,128*41,generator=rng)*.1
    other=torch.randn(drums.shape,generator=rng)*.08
    rejected=.21*drums-.1*other
    rejected[...,128*25:128*26]=0
    transition=model.fade("cpu")
    basis,_=model.features(drums,other,rejected,model.empty_state(drums),transition)
    assert torch.equal(basis[:,:,0],rejected)
    assert not torch.count_nonzero(basis[:,:,1:,:128])
    assert not torch.count_nonzero(basis[:,:,:,128*25:128*26])
    power=basis.double().reshape(2,2,3,-1,128).square().sum((1,4))
    assert torch.all(power[:,1:] <= power[:,:1]*(1+2e-7)+1e-22)
    state=model.empty_state(drums)
    chunks=[]
    for start,stop in ((0,3),(3,22),(22,41)):
        sl=slice(128*start,128*stop)
        values,state=model.features(drums[...,sl],other[...,sl],rejected[...,sl],state,transition)
        chunks.append(values)
    torch.testing.assert_close(torch.cat(chunks,-1),basis,rtol=2e-6,atol=1e-8)


def test_attribution_leaves_bass_and_vocals_untouched_and_closes_the_mix():
    w=torch.randn(1,2,257)*.02
    fields=torch.stack((w,-w,.5*w),2)
    d,b,v=.3*w,.2*w,.1*w
    weights=torch.tensor([.5,.25,-.125])
    out=model.allocate(w,d,b,v,fields,weights)
    assert torch.equal(out[:,1],b) and torch.equal(out[:,2],v)
    assert torch.equal(out[:,3],w-((out[:,0]+b)+v))


def test_attribution_optimization_requires_cuda():
    with pytest.raises(ValueError,match="CUDA"):
        model.solve(torch.eye(3,dtype=torch.float64),torch.ones(3,dtype=torch.float64),3)
