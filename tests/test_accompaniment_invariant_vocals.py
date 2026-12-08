import pytest
import torch

from stemgenrt import accompaniment_invariant_vocals as study


def test_pairing_is_seeded_complete_and_never_reuses_the_singers_own_artist():
    base=[dict(id=str((k,i)),name=str(i),root=k,artist=k+str(i%4),offset=128*i,guard="vocal_solo")
          for k in ("a","b") for i in range(17)]
    paired=study.pair_schedule(base,110)
    assert paired==study.pair_schedule(base,110) and paired!=study.pair_schedule(base,111)
    assert [(v["id"],v["offset"]) for v in paired]==[(v["id"],v["offset"]) for v in base]
    assert sorted(v["partner"]["id"] for v in paired)==sorted(v["id"] for v in base)
    assert all(a["artist"]!=a["partner"]["artist"] and a["root"]==a["partner"]["root"] for a in paired)
    with pytest.raises(ValueError,match="unique"):
        study.pair_schedule([*base,base[0]],110)


@pytest.mark.parametrize("guard",["vocal_solo","vocal_absent"])
def test_remixes_remove_the_backing_singer_and_share_exact_vocal_reference(guard):
    rng=torch.Generator().manual_seed(93)
    va,vb,oa,ob=[torch.rand((2,320),generator=rng) for _ in range(4)]
    a={"mixture":va+oa,"vocals":va,"other":oa}
    b={"mixture":vb+.25*ob,"vocals":vb,"other":.25*ob}
    w,target,truth,g,l=study.views(a,b,guard,128)
    assert .5<=g<=2. and 0<l<=1. and w.abs().max()<=.950001
    assert torch.equal(target[0],target[1]) and torch.equal(target[0],l*va)
    torch.testing.assert_close(w[1]-target[1],truth[1],atol=1e-6,rtol=1e-6)
    assert torch.equal(w[2],target[2]) if guard=="vocal_solo" else not target[2].any()
    if guard=="vocal_absent":torch.testing.assert_close(w[2],l*oa)
    quiet={k:torch.zeros_like(v) for k,v in a.items()}
    wave,_,_,scale,_=study.views(quiet,quiet,guard,128)
    assert not wave.any() and scale.isfinite()


def test_consistency_detects_background_changes_with_finite_local_gradients():
    rng=torch.Generator().manual_seed(98);mix=torch.randn((3,2,24),generator=rng)
    voice=torch.randn((3,2,24),generator=rng);voice[1]=voice[0];inst=.1*mix;other=mix-(inst+voice)
    base=voice+.2*torch.randn(voice.shape,generator=rng)
    identical=study.losses(mix,inst,base,base,voice,other,8)
    assert all(v.item()==0. for v in identical)
    candidate=base.clone();candidate[1]=candidate[0];candidate.requires_grad_()
    supervised,delta=study.losses(mix,inst,candidate,base,voice,other,8)
    assert delta<0
    grad,=torch.autograd.grad(.75*supervised+.25*delta,candidate)
    assert torch.isfinite(grad).all()
    with pytest.raises(ValueError):
        study.losses(mix,inst,base,base,voice,other,0)
