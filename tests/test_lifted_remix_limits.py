"""Check the new stereo projection without fitting or reading music."""
import pytest
import torch

from stemgenrt import foreground_ceiling as limit


@pytest.mark.parametrize("ratio",[0.,.125,.25,.375,.5,.8,1.,1.5,2.,-1.,-2.])
@pytest.mark.parametrize("scale",[1.e-6,.02,30.])
def test_explained_and_present_power_are_both_required(ratio,scale):
    x = torch.full((1,1,1,2,512),scale,dtype=torch.float64)
    p = ratio*x
    ref = limit.balls.energies(p,x)
    assert torch.equal(limit.allowance(x,ref,"uniform"),torch.ones_like(ref[...,0]))
    value = limit.allowance(x,ref,"joint").item()
    evidence = min(ratio**2,1.-(1.-ratio)**2)
    t = max(0.,min(1.,(16.*evidence-1.)/3.))
    assert value==pytest.approx(3.*t**2-2.*t**3,abs=1.e-10)


@pytest.mark.parametrize("seed",range(6))
@pytest.mark.parametrize("gain",[0.,.001,.2,.99,1.])
def test_exact_nearest_point_on_weighted_lens(seed,gain):
    """Reduce to the dry axis and one transverse axis and bound by a dense search."""
    g = torch.Generator().manual_seed(239+seed)
    a = torch.randn((128,3,2,8),generator=g,dtype=torch.float64)
    # Create diverse relative radii and requests, including nested balls.
    x,p,q = a.unbind(1)
    p = p*torch.linspace(.02,3.,128)[:,None,None]+x*torch.linspace(1.,-1.,128)[:,None,None]
    q = 4.*q
    w = torch.rand((8,),generator=g,dtype=torch.float64)+.02
    z = limit.project(x,p,q,w,gain)

    def norm(v):
        return (w*v.square()).sum((-1,-2))

    s,r = (1.+gain)*norm(p),norm(p-x)
    assert torch.all(norm(z)<=s+1.e-10)
    assert torch.all(norm(z-x)<=r+1.e-10)
    u = norm(x).sqrt()
    v = (w*q*x).sum((-1,-2))/u
    t = (norm(q)-v.square()).clamp_min(0.).sqrt()
    left = torch.maximum(-s.sqrt(),u-r.sqrt())
    right = torch.minimum(s.sqrt(),u+r.sqrt())
    assert torch.all(right>=left-1.e-12)
    f = torch.linspace(0.,1.,513,dtype=torch.float64)
    axial = left[:,None]+(right-left)[:,None]*f
    energy = torch.minimum(s[:,None]-axial.square(),r[:,None]-(axial-u[:,None]).square())
    gap = (t[:,None]-energy.clamp_min(0.).sqrt()).clamp_min(0.)
    cost = (v[:,None]-axial).square()+gap.square()
    assert torch.all(norm(z-q)<=cost.amin(1)+1.e-9)


@pytest.mark.parametrize("arm",limit.ARMS)
@pytest.mark.parametrize("scale",[0.,1.e-6,.002,.2,2.])
@pytest.mark.parametrize("ratio",[0.,.1,.4,.7,1.,1.5])
def test_stereo_post_taper_bounds(arm,scale,ratio):
    x = torch.randn((2,2,7*512),generator=torch.Generator().manual_seed(725))*scale
    p = (x[:,None]*ratio).expand(-1,3,-1,-1)
    q = x[:,None]+torch.roll(p,65,-1)*.8
    w = limit.taper()
    assert torch.equal(limit.protect(x,p,p,w,arm),p)
    y = limit.protect(x,p,q,w,arm)
    assert torch.isfinite(y).all()

    def energy(u):
        return u.double().unflatten(-1,(-1,512)).square().sum((2,4))

    t = max(0.,min(1.,(16.*min(ratio**2,2.*ratio-ratio**2)-1.)/3.))
    fraction = {"local":0.,"joint":t*t*(3.-2.*t),"uniform":1.}[arm]
    tol = 10.**(.0051/10.)
    assert torch.all(energy(y)<=tol*(1.+fraction)*energy(p))
    assert torch.all(energy(y.double()-x[:,None])<=tol*energy(p.double()-x[:,None]))
    for j in [0,511]:
        assert torch.equal(y[...,j::512],p[...,j::512])


@pytest.mark.parametrize("ratio,open_limit",[(.05,False),(.25,False),(.6,True),(.8,True)])
def test_lift_only_after_evidence(ratio,open_limit):
    x = torch.ones(1,2,512)
    p = (ratio*x[:,None]).expand(-1,3,-1,-1)
    q = 1.1*p
    w = limit.taper()
    held = limit.protect(x,p,q,w,"local")
    maxed = limit.protect(x,p,q,w,"uniform")
    actual = limit.protect(x,p,q,w,"joint")
    torch.testing.assert_close(held,p,rtol=2.e-6,atol=1.e-8)
    assert (maxed[...,32:480]>p[...,32:480]).all()
    torch.testing.assert_close(actual,maxed if open_limit else held)


@pytest.mark.parametrize("kind",["one","channel","partial","batch","taper","double","name","count"])
def test_reject_bad_power_inputs(kind):
    dry = torch.ones(2,2,512)
    p = torch.ones(2,3,2,512)
    q = p.clone()
    w = limit.taper()
    arm = "joint"
    if kind=="one":p = p[:,0]
    if kind=="channel":p,q = p[:,:,:1],q[:,:,:1]
    if kind=="partial":p,q,dry = p[...,:-1],q[...,:-1],dry[...,:-1]
    if kind=="batch":dry = dry[:1]
    if kind=="taper":w = w[1:]
    if kind=="double":q = q.double()
    if kind=="name":arm = "other"
    if kind=="count":q = q[:,:2]
    with pytest.raises(ValueError):
        limit.protect(dry,p,q,w,arm)
