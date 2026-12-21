import pytest
import torch

from stemgenrt import balanced_residual_vocal_target as study


def test_target_equalizes_fractional_errors_in_every_stereo_window():
    gen = torch.Generator().manual_seed(1234)
    v, o, y = [torch.randn(3, 2, 32, dtype=torch.float64, generator=gen) for _ in range(3)]
    target, fraction, error = study.target_windows(v, o, y, window=8)
    assert target.shape == (3, 2, 4, 8)
    assert (fraction <= 1).all()
    for b in range(3):
        for j in range(4):
            keep = slice(j*8,(j+1)*8)
            a, z, old = (wave[b,:,keep] for wave in (v,o,y))
            rv, ro = ((old-ref).norm() for ref in (a,z))
            expected = (ro*a+rv*z)/(rv+ro)
            torch.testing.assert_close(target[b,:,j],expected)
            for ref,radius in ((a,rv),(z,ro)):
                torch.testing.assert_close((target[b,:,j]-ref).norm()/radius,fraction[b,0,j,0])
    assert error.max() < 1e-14


@pytest.mark.parametrize("exact", ["vocal", "other", "both"])
def test_perfect_reference_is_preserved(exact):
    x=torch.ones(1,2,16)
    v=x if exact in ("vocal","both") else x*.5
    other=x if exact in ("other","both") else -x
    target, fraction, error=study.target_windows(v,other,x,8)
    assert torch.equal(target.flatten(-2),x)
    assert torch.all(fraction==(0 if exact=="both" else 1))
    assert not error.any()


def test_ordinary_and_balanced_losses_share_targets_and_only_emitted_audio_receives_gradient():
    g=torch.Generator().manual_seed(52)
    mix, db, y, inc, v, o=[torch.randn(3,2,32,generator=g) for _ in range(6)]
    y.requires_grad_()
    v.requires_grad_()
    ordinary=y.mean()
    raw,first=study.target_loss(mix,db,y,inc,v,o,ordinary,apply=False,window=8)
    loss,second=study.target_loss(mix,db,y,inc,v,o,ordinary,apply=True,window=8)
    assert raw is ordinary and first==second and first["windows"]==12
    loss.backward()
    assert v.grad is None and y.grad is not None and y.grad.isfinite().all() and y.grad.norm()>0
    at_baseline,_=study.target_loss(mix,db,inc,inc,v,o,ordinary,apply=True,window=8)
    assert at_baseline==0
    with pytest.raises(ValueError, match="complete"):
        study.target_windows(v,o,inc,7)
