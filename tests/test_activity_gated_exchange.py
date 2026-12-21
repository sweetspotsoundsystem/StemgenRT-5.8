import numpy as np
import pytest
import torch

from stemgenrt import activity_gated_exchange as bank,activity_gated_exchange_training as fit


def data(n):
    rng=np.random.default_rng(2014)
    d,b,v,o=rng.normal(0,.11,(4,2,n)).astype(np.float32)
    w=((d+b)+v)+o
    return w,np.stack((d,b,v,w-((d+b)+v)))


@pytest.mark.parametrize("arm",bank.ARMS)
def test_portable_exchange_agrees_with_torch_and_arbitrary_chunk_boundaries(arm):
    m,y=data(2065);weights=np.random.default_rng(312).normal(0,.03,60)
    native=bank.Exchange(arm,weights);one=native.process(m,y)
    native.reset()
    many=[]
    for i in range(0,len(m.T),137):
        many.append(native.process(m[:,i:i+137],y[...,i:i+137]))
    np.testing.assert_array_equal(one,np.concatenate(many,axis=-1))
    torch_output=fit.predict(torch.from_numpy(m),torch.from_numpy(y),torch.from_numpy(weights),arm,start=8,stop=m.shape[1])
    np.testing.assert_allclose(one[...,8:],torch_output.numpy(),rtol=1e-6,atol=1e-7)
    np.testing.assert_array_equal(one[3],m-((one[0]+one[1])+one[2]))


def test_gated_single_source_has_no_leakage_or_first_hop_activity():
    m,_=data(2529);y=np.zeros((4,*m.shape),np.float32);y[2]=m
    weights=np.linspace(-.1,.1,60)
    np.testing.assert_array_equal(bank.Exchange("gated",weights).process(m,y),y)
    gains=fit.envelopes(torch.from_numpy(y))
    assert not torch.any(gains)
    w,mixed=data(525)
    assert not torch.any(fit.envelopes(torch.from_numpy(mixed))[:128])
    virtual={k:dict(frames=10,mix_energy=100.,target_energy=[1.]*4,errors={"original":[2.]*4,"gated":[1.]*4}) for k in fit.KINDS}
    scores=fit.artist([{"views":virtual}],"gated","original")
    assert set(scores)=={*fit.ROLES,"four_stems",*fit.KINDS[1:],"vocals_interventions"}
    with pytest.raises(RuntimeError):
        fit.statistics(torch.zeros(2,100),None,None,None)
