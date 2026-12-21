import numpy as np
import torch

from stemgenrt import bounded_residual_vocals as bounds, dual_bound_bass
from stemgenrt import parallel_residual_vocals as playback, parallel_vocal_regret as train
from stemgenrt import vocal_correction_shrinkage as shrink
from stemgenrt.vocal_projection_roundoff import difference


def test_roundoff_repair_retains_a_feasible_vocal_correction_and_replays_in_the_training_forward():
    rng=torch.Generator().manual_seed(223)
    shape=(128,2,128)
    mix=.1*torch.randn(shape,generator=rng)
    voice=.98*mix+.001*(.1*torch.randn(shape,generator=rng))
    extra=-mix+.04*(.1*torch.randn(shape,generator=rng))
    proposal=voice+.7*extra
    original=dual_bound_bass.project(mix,voice,proposal,.05)
    refined=dual_bound_bass.project(mix,voice,proposal,.05,refine_roundoff=True)
    affected=(original==voice).all((1,2)) & (original!=refined).any((1,2))
    assert affected.any()
    assert torch.equal(original[~affected],refined[~affected])
    bounds.bound_ratios(mix,voice,refined)
    assert ((refined[affected]-proposal[affected]).double().square().sum((1,2))
            <(voice[affected]-proposal[affected]).double().square().sum((1,2))).all()
    fraction,_=shrink.activity(mix,voice)
    knots=torch.full((3,),.75,dtype=torch.float64)
    for active in (False,True):
        x=extra.clone().requires_grad_(True)
        actual=train.deployed_vocal(mix,voice,x,fraction,knots,refine_roundoff=active)
        want=playback.correction(mix,voice,extra,fraction,knots,refine_roundoff=active)
        torch.testing.assert_close(actual,want,rtol=0,atol=0)
        actual.square().sum().backward()
        assert x.grad.isfinite().all() and x.grad.abs().sum()>0


def test_waveform_comparison_uses_the_original_relative_tolerance_and_keeps_a_partial_hop():
    a=np.ones((4,2,141),np.float32);b=a.copy()
    a[2,0,127]+=1e-4
    a[2,0,139]+=1e-3
    stats=difference(a,b,2e-5,2e-4)
    assert stats["vocals"]["samples_outside_tolerance"]==1
    assert stats["vocals"]["hops_outside_tolerance"]==[1]
    assert stats["other"]["maximum"]==0.
