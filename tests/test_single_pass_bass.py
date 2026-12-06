import pytest
import torch

from stemgenrt import single_pass_bass as student


def test_causal_design_carries_history_across_independent_block_sizes():
    rng=torch.Generator().manual_seed(9371)
    m=torch.randn(1,2,6912,generator=rng)*.1
    b=torch.randn(m.shape,generator=rng)*.02;d=torch.randn(m.shape,generator=rng)*.03
    full,_=student.design(m,b,d)
    state=None;blocks=[]
    for a,z in ((0,3072),(3072,6144),(6144,6912)):
        v,state=student.design(m[...,a:z],b[...,a:z],d[...,a:z],state);blocks.append(v)
    torch.testing.assert_close(torch.cat(blocks,-1),full,atol=5e-7,rtol=1e-5)
    mirrored,_=student.design(m.flip((1,)),b.flip((1,)),d.flip((1,)))
    torch.testing.assert_close(full.flip((1,)),mirrored)


def test_pure_or_absent_bass_bypasses_all_learned_coefficients():
    m=torch.randn(1,2,5120,generator=torch.Generator().manual_seed(48))*.06
    for b in (m,torch.zeros_like(m)):
        features,_=student.design(m,b,.1*m)
        assert not torch.count_nonzero(features)
    with pytest.raises(ValueError,match="CUDA"):
        student.solve(torch.eye(student.WIDTH,dtype=torch.float64),torch.zeros(student.WIDTH,2,dtype=torch.float64))
