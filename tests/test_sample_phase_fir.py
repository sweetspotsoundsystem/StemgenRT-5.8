import numpy as np
import pytest
import torch

from stemgenrt import sample_phase_fir as audio,sample_phase_fir_training as study


@pytest.mark.parametrize("arm",audio.ARMS)
def test_causal_portable_filter_matches_design_across_partial_chunks_and_reset(arm):
    rng=np.random.default_rng(765)
    wave=rng.normal(0,.1,(2,401)).astype(np.float32)
    d,b,v=rng.normal(0,.04,(3,2,401)).astype(np.float32)
    stems=np.stack((d,b,v,wave-((d+b)+v)))
    weights=rng.normal(0,.004,(140,3))
    runtime=audio.Correction(arm,weights)
    full=runtime.process(wave,stems)
    runtime.reset();parts=[]
    for l,r in ((0,1),(1,1),(1,34),(34,128),(128,202),(202,401)):
        parts.append(runtime.process(wave[:,l:r],stems[...,l:r]))
    np.testing.assert_array_equal(full,np.concatenate(parts,axis=-1))
    np.testing.assert_array_equal(full[3],wave-((full[0]+full[1])+full[2]))
    x=torch.from_numpy(np.concatenate((wave[None],stems[:3])))
    expected=study.corrected(x,torch.from_numpy(stems),torch.from_numpy(weights),arm,34,401)
    np.testing.assert_allclose(full[...,34:],expected.numpy(),atol=5e-8,rtol=1e-7)
    runtime.reset()
    changed=wave.copy();changed[:,300:]+=.1
    moved=stems.copy();moved[3]=changed-((d+b)+v)
    np.testing.assert_array_equal(full[...,:300],runtime.process(changed,moved)[...,:300])


def test_physical_teacher_target_projects_all_four_stems_and_fit_rejects_cpu():
    gen=torch.Generator().manual_seed(880)
    base,teacher,true=[torch.randn(4,2,351,generator=gen) for _ in range(3)]
    optimum=study.target_delta(base,teacher,true).reshape(2,351,3).permute(2,0,1)
    desired=.75*(teacher.double()-base)+.25*(true.double()-base)
    joint=torch.cat((optimum,-optimum.sum(dim=0,keepdim=True)))
    torch.testing.assert_close((joint-desired)[1:],(joint-desired)[:1].expand(3,-1,-1))
    with pytest.raises(RuntimeError):
        study.solve(torch.eye(140,dtype=torch.float64),torch.ones(140,3,dtype=torch.float64))
