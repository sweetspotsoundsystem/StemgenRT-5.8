import pytest
import torch
from stemgenrt import context_readout as method
from stemgenrt.bounded_readout_evaluation import excess
from stemgenrt.context_readout_training import schedule,students


def test_zero_identity_polarity_stereo_and_temporal_alignment():
    torch.manual_seed(426)
    mix,drum,bass,vocals=torch.randn(4,2,2,1024)
    past=torch.randn(2,2,method.HISTORY)
    for arm in method.RECIPE.arms:
        head=method.ContextReadout(arm).eval().requires_grad_(False)
        assert torch.equal(head(mix,drum,bass,vocals,past)[0],bass)
        head.decoder.weight.normal_(std=.1)
        args=(mix,drum,bass,vocals)
        result=head(*args,past)
        assert excess(mix,(bass,vocals),result)<2e-6
        polarity=head(*[-x for x in args],-past)
        stereo=head(*[x.flip((1,)) for x in args],past.flip((1,)))
        for i in range(2):
            torch.testing.assert_close(polarity[i],-result[i])
            torch.testing.assert_close(stereo[i],result[i].flip((1,)))
        joined=torch.cat((past,mix),-1)
        chunks=[head(*(x[...,j:j+128] for x in args),joined[...,j:j+method.HISTORY]) for j in range(0,1024,128)]
        for i in range(2):
            torch.testing.assert_close(torch.cat([item[i] for item in chunks],-1),result[i],atol=6e-7,rtol=3e-5)
        changed=head(*args,-past)
        if arm=="current":
            assert torch.equal(result[0],changed[0])
        else:
            assert not torch.equal(result[0][...,:128],changed[0][...,:128])
            torch.testing.assert_close(result[0][...,method.HISTORY:],changed[0][...,method.HISTORY:])


def test_context_schedule_reuses_each_donor_once_with_disjoint_artist_ids():
    items=[{"artist":str(i),"root":str(i//3),"clips":[{"id":str(i),"offset":j*128} for j in range(24)]} for i in range(6)]
    result=schedule(items,42)
    assert result==schedule(items,42)
    original=[(r["id"],r["offset"]) for r in result if r["donor"] is None]
    remixed=[r for r in result if r["donor"] is not None]
    assert len(original)==len(set(original))==144
    assert sorted(original)==sorted((r["donor"]["id"],r["donor"]["offset"]) for r in remixed)
    assert all(r["id"]!=r["donor"]["id"] and int(r["id"])//3==int(r["donor"]["id"])//3 for r in remixed)


def test_contextual_experimental_fit_requires_gpu():
    with pytest.raises(ValueError,match="requires CUDA"):
        students(torch.device("cpu"))
