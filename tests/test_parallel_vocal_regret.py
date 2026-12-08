import torch

from stemgenrt import parallel_vocal_regret as study, parallel_residual_vocals as early
from stemgenrt import vocal_correction_shrinkage as shrink


def test_deployed_postgain_is_exact_and_carries_the_projected_derivative():
    rng=torch.Generator().manual_seed(871)
    m=torch.randn(3,2,384,generator=rng)*.2
    with torch.inference_mode():
        v=m*.45
    delta=(torch.randn(3,2,384,generator=rng)*.02).requires_grad_()
    fraction,_=shrink.activity(m,v,torch.zeros((3,2,15),dtype=torch.float64))
    knots=torch.full((3,),.75,dtype=torch.float64)
    y=study.deployed_vocal(m,v,delta,fraction,knots)
    assert torch.equal(y.detach(),early.correction(m,v,delta.detach(),fraction,knots))
    y.square().sum().backward()
    assert torch.isfinite(delta.grad).all() and delta.grad.abs().sum()>0


def test_tail_regret_prioritizes_a_damaged_window_and_agrees_at_the_incumbent():
    shape=(3,2,16*study.WINDOW)
    mix=torch.full(shape,.4);instruments=mix*.3;ref=mix*.5
    zero=torch.zeros_like(ref);vx=ref-.02;ox=mix-(instruments+ref)+.025
    mean,tail,r=study.objectives(mix,instruments,ref,ref,vx,ox)
    assert abs(mean)<1e-14 and abs(tail)<1e-14 and torch.equal(r,torch.zeros_like(r))
    change=zero.clone();change[...,:study.WINDOW]=.1
    pred=(ref+change).requires_grad_()
    mean,tail,_=study.objectives(mix,instruments,pred,ref,vx,ox)
    gradient=torch.autograd.grad(tail,pred)[0]
    assert tail>mean>0 and gradient[...,:study.WINDOW].abs().mean()>gradient[...,-study.WINDOW:].abs().mean()
