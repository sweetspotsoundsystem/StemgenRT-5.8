import numpy as np
import pytest
import torch
from stemgenrt import spectral_confidence as method
from stemgenrt.spectral_confidence_training import students, weighted_sign_loss


@torch.inference_mode()
def test_identity_bounded_reversal_and_literal_derived_features():
    torch.manual_seed(83)
    mix, drum, b, v = torch.randn(4, 2, 2, 384)
    delta = .002*torch.randn(2, *b.shape)
    fb, fv = b+delta[0], v+delta[1]
    memory = torch.randn(2,3,sum(method.MEMORY_WIDTHS))
    args = (mix,drum,b,v,fb,fv,memory)
    for arm in method.RECIPE.arms:
        gate=method.SpectralConfidence(arm).eval()
        features=gate.features(*args)
        assert features.shape==(2,3,568)
        assert torch.equal(features[...,:544],memory)
        x=mix[0,:,:128].double().numpy()
        y=(fb-b)[0,:,:128].double().numpy()
        wanted=(x*y).mean()/np.sqrt(np.mean(x*x)*np.mean(y*y))
        assert abs(features[0,0,558].item()-wanted)<1e-6
        original=gate(*args)
        assert torch.equal(original[0],fb) and torch.equal(original[1],fv)
        gate.network[-1].bias.fill_(-1.)
        changed=gate(*args)
        for base, fitted, output in zip((b,v),(fb,fv),changed,strict=True):
            expected=base if arm=="positive" else base-(fitted-base)
            torch.testing.assert_close(output,expected,rtol=3e-6,atol=3e-7)


def test_confidence_supervision_prefers_the_physical_error_sign_and_requires_cuda():
    with pytest.raises(ValueError,match="CUDA"):
        students(torch.device("cpu"))
    torch.manual_seed(13)
    base=torch.rand(3,2,2,256)
    fitted=base+.002*torch.randn_like(base)
    truth=base+3*(fitted-base)
    m=torch.full((3,2,2),2.)
    assert weighted_sign_loss(m,base,fitted,truth)<weighted_sign_loss(-m,base,fitted,truth)
    assert weighted_sign_loss(-m,base,fitted,2*base-truth)<weighted_sign_loss(m,base,fitted,2*base-truth)


@torch.inference_mode()
def test_global_memory_sequence_matches_every_streamed_final_state():
    from stemgenrt.banded import BandSeparator
    model=BandSeparator(sources=("vocals",),band_width=16,global_width=32,layers=1).eval()
    torch.manual_seed(28)
    wave=torch.randn(1,2,128*7)
    full,memory=model.render(wave,return_memory=True)
    native=model.render(wave)
    assert torch.equal(native.deployed,full.deployed)
    state=None;states=[]
    for part in wave.split(128,dim=-1):
        current,sequence=model.render(part,state,return_memory=True)
        state=current.state
        assert torch.equal(sequence[:,0],state.global_hidden[-1])
        states.append(state.global_hidden[-1])
    torch.testing.assert_close(memory,torch.stack(states,dim=1),rtol=4e-5,atol=5e-6)
