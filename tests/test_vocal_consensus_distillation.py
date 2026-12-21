import pytest
import torch

from stemgenrt import vocal_consensus_distillation as model


def test_uniform_teacher_matches_total_movement_but_changes_different_windows():
    base=torch.zeros((3,2,16),dtype=torch.float32)
    alternate=torch.ones_like(base)
    mix=torch.ones_like(base)*2.
    truth=torch.tensor([.2,-.1,.8,.1]).repeat_interleave(4).repeat(3,2,1)
    implied=torch.tensor([.9,.3,.6,-.3]).repeat_interleave(4).repeat(3,2,1)
    bank,den,trace=model.targets(mix,base,base,alternate,truth,mix-implied,window=4)
    plain,local=(bank[a] for a in model.RECIPE.arms)
    assert trace["moved_windows"]==[2,2,2] and trace["windows_per_view"]==4
    assert torch.all(plain>0) and (local==0).any()
    torch.testing.assert_close(plain.square().sum((1,2)),local.square().sum((1,2)),atol=2e-12,rtol=1e-12)
    x=base.clone().requires_grad_()
    a,b=(model.distillation_loss(x,target,den) for target in (plain,local))
    torch.testing.assert_close(a,b,atol=2e-14,rtol=1e-12)
    ga=torch.autograd.grad(a,x)[0];gb=torch.autograd.grad(b,x)[0]
    assert ga.isfinite().all() and gb.isfinite().all() and not torch.equal(ga,gb)
    same,den,_=model.targets(base,base,base,base,base,base,window=4)
    assert torch.all(den>0) and all(torch.count_nonzero(v)==0 for v in same.values())


def test_same_domain_permutation_preserves_all_exposures_and_never_pairs_an_artist_with_itself():
    source=[dict(id=str(n),artist=str(n//2),root="studio",offset=n*128) for n in range(8)]
    views=model.paired_epoch(source,42)
    assert views==model.paired_epoch(source,42)
    assert sorted(v["id"] for v in views)==sorted(x["id"] for x in source)
    assert sorted(v["partner"]["id"] for v in views)==sorted(x["id"] for x in source)
    assert all(v["artist"]!=v["partner"]["artist"] for v in views)
    with pytest.raises(ValueError):
        model.paired_epoch(source[:3],42)
