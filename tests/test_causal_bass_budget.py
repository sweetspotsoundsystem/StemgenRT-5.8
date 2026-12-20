import numpy as np
import pytest
import torch

from stemgenrt import causal_bass_budget as budget


def test_saved_error_permits_a_later_proposal_and_expires_at_reset():
    m=torch.zeros(1,2,17*128)
    parent=torch.ones_like(m)
    y=parent.clone()
    y[...,:128]=0.
    y[...,128:256]=1.25
    y[...,15*128:16*128]=0.
    y[...,16*128:]=1.25
    out,_,stats=budget.step(m,parent,y,16)
    assert torch.equal(out[...,128:256],y[...,128:256])
    assert torch.equal(out[...,16*128:],parent[...,16*128:])
    assert stats["extra_accepted_hops"].item()==1


@pytest.mark.parametrize("width",[16,172])
def test_chunk_state_and_every_real_prefix_against_scalar_accounting(width):
    gen=torch.Generator().manual_seed(27)
    n=(width+13)*128+73
    m,b,y=(torch.randn(1,2,n,generator=gen) for _ in range(3))
    pieces=[];state=None;count=0
    for left,end in ((0,7*128),(7*128,19*128),(19*128,n)):
        out,state,stats=budget.step(m[...,left:end],b[...,left:end],y[...,left:end],width,state)
        pieces.append(out);count+=stats["extra_accepted_hops"].item()
    whole,_,stats=budget.step(m,b,y,width)
    torch.testing.assert_close(torch.cat(pieces,-1),whole,atol=2e-7,rtol=0)
    assert stats["extra_accepted_hops"].item()==count
    balance=0.;used=total=0.
    for k,at in enumerate(range(0,n,128)):
        if k%width==0:balance=0.;used=total=0.
        sl=slice(at,at+128);center,parent,proposal,actual=(x[0,:,sl].double().numpy() for x in (m,b,y,whole))
        original=np.sum((parent-center)**2);power=np.sum((proposal-center)**2);limit=original+balance
        expected=center+(proposal-center)*min(1.,np.sqrt(limit/max(power,1e-300)))
        np.testing.assert_allclose(actual,expected,rtol=0,atol=5e-7)
        balance=max(0.,balance+original-power);total+=original;used+=np.sum((actual-center)**2)
        assert used<=total+max(3e-12,3e-6*total)
    with pytest.raises(ValueError):budget.step(m[...,:128],b[...,:128],y[...,:128],width,state)
