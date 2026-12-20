import pytest
import torch

from stemgenrt import offset_vocal_distillation as method


def test_native_and_offset_targets_share_normalization_and_physical_loss():
    mix=torch.ones((3,2,128),dtype=torch.float32)
    base=torch.zeros_like(mix);offset=base.clone()
    offset[0].fill_(1.)
    d=method.denominator(mix,base,offset)
    torch.testing.assert_close(d,torch.tensor([256.,.256,.256],dtype=torch.float64))
    first,second=method.RECIPE.arms
    functions=method.objectives({first:base,second:offset},d,{"passes":3})
    for arm,value in ((first,.5),(second,.5+.75*.35)):
        actual,info=functions[arm](mix,None,base,base,None,None,torch.tensor(2.))
        assert actual.item()==pytest.approx(value) and info["passes"]==3
        assert info["distillation_loss"]==pytest.approx((value-.5)/.75)
    torch.testing.assert_close(method.denominator(base,base,base),torch.full((3,),256e-12,dtype=torch.float64))
    with pytest.raises(ValueError):
        method.denominator(mix[:1],base,offset)


def test_frozen_acoustic_teacher_requires_cuda():
    wave=torch.zeros((3,2,128))
    with pytest.raises(RuntimeError,match="CUDA"):
        method.targets(wave,wave,wave,64,lambda x:x)
