import numpy as np
import pytest
import torch

from stemgenrt import hopwise_solo_bass as model


@pytest.mark.parametrize("arm", ["strict","relaxed"])
def test_physical_stereo_hop_bound_and_tail(arm):
    generator = torch.Generator().manual_seed(21)
    m, b, delta = (torch.randn(2,2,321,generator=generator) for _ in range(3))
    y = b + 1.7*delta
    result = model.project(m,b,y,model.RADII_DB[arm])
    joined = torch.cat([model.project(v[0],v[1],v[2],model.RADII_DB[arm])
                        for v in zip(m.split(128,-1),b.split(128,-1),y.split(128,-1),strict=True)],-1)
    torch.testing.assert_close(result,joined,atol=0,rtol=0)
    for i in range(2):
        for start in range(0,m.shape[-1],128):
            sl = slice(start,start+128)
            center,base,src,out = (v[i,:,sl].double().numpy() for v in (m,b,y,result))
            radius = np.linalg.norm(base-center)*10**(model.RADII_DB[arm]/20)
            scale = min(1.,radius/np.linalg.norm(src-center))
            np.testing.assert_allclose(out,center+scale*(src-center),atol=2e-7)
            assert np.linalg.norm(out-center) <= radius + 2e-7


def test_feasible_and_zero_radius_predictions_are_preserved():
    mix = torch.rand(1,2,257)
    base = -mix
    for db in model.RADII_DB.values():
        assert torch.equal(model.project(mix,base,mix,db),mix)
        assert torch.equal(model.project(mix,base,base,db),base)
        assert torch.equal(model.project(mix,mix,base,db),mix)
    with pytest.raises(ValueError):
        model.project(mix[:,:,:0],base[:,:,:0],mix[:,:,:0],0.)
