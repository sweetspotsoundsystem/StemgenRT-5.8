import torch

from stemgenrt import vocal_priority_training as method


def test_tangent_step_preserves_primary_slope_and_uses_remaining_secondary_descent():
    g=torch.tensor([1.,2.,-3.,.1],dtype=torch.float64)
    o=torch.tensor([-.8,.5,.7,2.],dtype=torch.float64)
    delta=torch.tensor([.0011,-.0014,.0003,.0009],dtype=torch.float64)
    step=method.tangent_step(g,o,delta)
    assert abs(torch.dot(step,g))<1e-15
    assert torch.dot(step,o)<0 and 0<step.norm()<.5*delta.norm()
    perpendicular=o-torch.dot(g,o)*g/torch.dot(g,g)
    torch.testing.assert_close(step,-.5*delta.norm()*perpendicular/o.norm())
    for secondary in (torch.zeros_like(o),2*g,-3*g):
        torch.testing.assert_close(method.tangent_step(g,secondary,delta),torch.zeros_like(g),atol=1e-16,rtol=0)
    assert torch.count_nonzero(method.tangent_step(torch.zeros_like(g),o,delta))==0
    assert torch.count_nonzero(method.tangent_step(g,o,torch.zeros_like(delta)))==0


def test_vocal_priority_rule_requires_vocal_improvement_over_the_previous_trained_expert():
    def stat(x):
        return dict(mean=x,ci95=[x-.002,x+.002],ci975=[x-.003,x+.003])
    t={k:stat(.05) for k in ("vocals","other","four_stems",*method.prior.study.KINDS[1:])}
    t.update(drums=stat(0),bass=stat(0))
    older={"vocals":stat(.013),"four_stems":stat(0)}
    assert all(method.criteria(t,.001,.01,older).values())
    assert not method.criteria(t,.001,.01,older|{"vocals":dict(mean=.016,ci95=[-.001,.03])})["previous_vocals"]
    assert not method.criteria(t,.001,.01,older|{"four_stems":stat(-.0001)})["previous_four"]
    assert not method.criteria(t|{"other":stat(.0399)},.001,.01,older)["other"]
