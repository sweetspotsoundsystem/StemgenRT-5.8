import numpy as np
import pytest
import torch

from stemgenrt import native_vocal_reachability as study


def test_inverse_correction_reaches_a_feasible_target_with_fixed_shrinkage():
    mix=torch.ones(1,2,1027);parent=mix*.45
    target=parent*1.001
    value,raw=study.inverse_target(mix,parent,target)
    torch.testing.assert_close(value,target,atol=6e-8,rtol=0)
    torch.testing.assert_close(raw,(target-parent)/(.7*.75))
    limited,_=study.inverse_target(mix,parent,2*mix)
    assert torch.all(limited<2*mix)
    assert torch.all(study.bounds.bound_ratios(mix,parent,limited)<=10**(.05/10))
    with pytest.raises(ValueError):
        study.inverse_target(mix,parent[0],target)


def test_training_only_virtual_vocal_preserves_both_rhythm_waveforms_and_closure():
    wave=np.random.default_rng(80).normal(size=(2,701)).astype(np.float32)*.2
    def fake(x):
        phase=((np.arange(x.shape[-1],dtype=np.float32)%128)/127.)
        d,b,parent=.12*x,.18*x,.36*x
        v=parent+.06*phase*x
        return np.stack((d,b,v,x-((d+b)+v))),parent
    outputs,info=study.waveforms(wave,fake,"cpu")
    assert set(outputs)=={"original","offline_vocal","reachable"} and len(info["raw_target_sha256"])==64
    for y in outputs.values():
        np.testing.assert_array_equal(y[:2],outputs["original"][:2])
        np.testing.assert_array_equal(y[3],wave-((y[0]+y[1])+y[2]))
    assert np.any(outputs["offline_vocal"][2]!=outputs["original"][2])
