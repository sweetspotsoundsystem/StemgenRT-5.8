from types import SimpleNamespace

import pytest
import torch

from stemgenrt import drum_conditioned_bass as method


class DelayedIdentity:
    def render(self,wave,state=None):
        prior=wave.new_zeros((*wave.shape[:-1],128)) if state is None else state
        signal=torch.cat((prior,wave),-1)
        actual=signal[...,:wave.shape[-1]]
        return SimpleNamespace(state=signal[...,-128:],delayed_mixture=actual,deployed=actual[:,None])


@pytest.mark.parametrize("n",[1,128,129,1203])
def test_full_stream_carries_alignment_over_partial_eof(n):
    wave=torch.randn(2,2,n,generator=torch.Generator().manual_seed(72))
    assert torch.equal(method.stream(DelayedIdentity(),wave,"cpu",block=256),wave)


def test_protection_bypasses_exact_solo_and_absent_bass():
    wave=torch.ones(1,2,8231)*.05
    assert not method.activity(wave,wave,"cpu").any()
    assert not method.activity(wave,torch.zeros_like(wave),"cpu").any()
    full=method.activity(wave,.4*wave,"cpu")
    assert full.shape==(1,8231) and (full[:,-1024:]==1.).all()
    changed=wave.clone();changed[...,4096:]=0
    torch.testing.assert_close(method.activity(changed,.4*changed,"cpu")[:,:4096],full[:,:4096])


def test_calibration_enforces_cuda_before_a_fit():
    v=torch.ones(1,dtype=torch.float64)
    with pytest.raises(ValueError,match="CUDA"):method.limited_gain(v,v)
