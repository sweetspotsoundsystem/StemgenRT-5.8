import numpy as np
import pytest
import torch

from stemgenrt import repeated_backing_vocals as passages,repeated_backing_training as training


def estimates(n):
    rng=np.random.default_rng(762)
    y=rng.normal(0,.04,(4,2,n)).astype(np.float32)
    y[3]*=np.sin(np.arange(n,dtype=np.float64)*.00007).astype(np.float32)
    m=((y[0]+y[1])+y[2])+y[3];y[3]=m-((y[0]+y[1])+y[2])
    return m,y


@pytest.mark.parametrize("arm",passages.ARMS)
def test_weighted_backing_synthesis_matches_six_waveform_features(arm):
    m,y=estimates(230901);p=passages.Passages(torch.from_numpy(y));w=torch.linspace(.1,.9,6,dtype=torch.float64)
    z,diagnostics=p.corrections(arm);weighted,other=p.corrections(arm,w);assert diagnostics==other
    assert diagnostics["three_donors"]>0 and diagnostics["active_grids"]>0 and z.abs().max()>1e-7
    torch.testing.assert_close(weighted[0],torch.einsum("k,kct->ct",w,z),rtol=1e-11,atol=1e-12)
    actual=passages.render(m,y,arm,w);np.testing.assert_array_equal(actual[:2],y[:2])
    np.testing.assert_array_equal(actual[3],m-((y[0]+y[1])+actual[2]))
    idx,scale,gate,_=p.donors(arm);q=torch.arange(p.grids)[gate>0,None];chosen=idx[gate>0]
    assert ((chosen-q).abs()>=54).all() and (chosen.sort(1).values.diff(dim=1)>=11).all()


def test_short_silent_recording_and_cpu_fit_guard():
    m=np.zeros((2,79),np.float32);y=np.zeros((4,2,79),np.float32)
    np.testing.assert_array_equal(passages.render(m,y,"matched",np.ones(6)),y)
    with pytest.raises(RuntimeError,match="CUDA"):training.equations(torch.zeros(1),None,None)
    with pytest.raises(RuntimeError,match="CUDA"):training.solve(torch.eye(6),torch.ones(6))
