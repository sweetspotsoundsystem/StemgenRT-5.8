"""Check the protected waveform from scratch, including boundaries and rank loss."""
import numpy as np
import pytest
import torch

from stemgenrt import pair_protection as algorithm


def pack(x,d,b,v):
    return torch.stack((d,b,v,x-((d+b)+v)),1)


def example(frames):
    rng = torch.Generator().manual_seed(938)
    x,d,b,v,a,c = torch.randn(6,3,2,frames,generator=rng)
    return x,pack(x,d,b,v),pack(x,.6*d+.3*a,.7*b+.2*c,v)


@pytest.mark.parametrize("mode", algorithm.METHODS)
@pytest.mark.parametrize("n,offset", [(1,0),(87,52),(128,0),(257,0),(3047,127)])
def test_physical_energy_limits_and_edges(mode,n,offset):
    x,base,proposed = example(n)
    result = algorithm.protect(x,base,proposed,mode,offset=offset)
    np.testing.assert_array_equal(result[:,2],base[:,2])
    assert torch.equal(result[:,3],x-((result[:,0]+result[:,1])+result[:,2]))
    bounds = [0,*range(128-offset,n,128),n]
    for l,r in zip(bounds,bounds[1:]):
        np.testing.assert_array_equal(result[..., [l,r-1]],base[..., [l,r-1]])
        for ref in (0.,x[:,None,...,l:r].double().numpy()):
            before, after = ((v[...,l:r].double().numpy()-ref)**2 for v in (base,result))
            assert (np.sum(after,(-1,-2))<=np.sum(before,(-1,-2))).all()
    parts = [algorithm.protect(x[...,l:r],base[...,l:r],proposed[...,l:r],mode,offset=(offset+l)%128)
             for l,r in zip(bounds,bounds[1:])]
    assert torch.equal(torch.cat(parts,dim=-1),result)
    if n>500:
        assert not torch.equal(result,base)


def test_orthogonal_case_unchanged_axial_products():
    x,b,p = (v.double() for v in example(128))
    a,r = b[:,0],b[:,3]
    w = algorithm.taper(x)
    u = algorithm.transfer(x,a,r,p[:,0]-a,w,"orthogonal")
    assert torch.max(torch.abs((u*x).sum((1,2)))) < 1.e-10
    assert torch.max(torch.abs((u*(a+r-x)).sum((1,2)))) < 1.e-10
    assert torch.count_nonzero(u)>0


def test_active_faces_reach_at_least_the_restricted_solution():
    x,b,p = (v.double() for v in example(128))
    for k in range(3):
        a,r = b[:,k],b[:,3]
        wanted = p[:,(k+1)%3]-a
        u = [algorithm.transfer(x,a,r,wanted,1.,m) for m in algorithm.METHODS]
        for step in u:
            residual = ((a-r+step)*step).sum((-1,-2)) + (x*step).sum((-1,-2)).abs()
            residual += ((a+r-x)*step).sum((-1,-2)).abs()
            assert torch.max(residual)<1.e-10
        score = torch.stack([(t-wanted).square().sum((-1,-2)) for t in u])
        assert torch.all(score[2]<=torch.min(score[:2],dim=0).values+1.e-5*score[0])


def test_rank_degenerate_silence_unchanged_identity_and_rejection():
    x,y,p=example(511)
    for mode in algorithm.METHODS:
        assert torch.equal(algorithm.protect(x,y,y,mode),y)
        for a in (torch.zeros_like(x),x):
            b = pack(a,a,a*0.,a*0.)
            other = pack(a,p[:,0],p[:,1],b[:,2])
            assert torch.equal(algorithm.protect(a,b,other,mode),b)
    with pytest.raises(ValueError):
        algorithm.protect(x,y,p.flip(1))
    with pytest.raises(ValueError):
        algorithm.protect(x,y,p,mode="unknown")
    with pytest.raises(ValueError):
        algorithm.protect(x,y+1.,p)


def test_guarded_arm_inputs_and_batch_independence():
    from stemgenrt import pair_protection_evaluation as study, rhythm_sum
    x,y,z=example(2048)
    updates=study.proposals(x,y,z)
    assert tuple(updates)==study.CANDIDATES
    baseline=dict(rhythm_sum.predictions(x,y,z))
    for key in study.ARMS:
        assert torch.equal(updates[key],baseline[key])
        safe=updates["safe_"+key]
        assert study.certify(x,y,safe)==128
        for j in range(len(x)):
            independent=algorithm.protect(x[j:j+1],y[j:j+1],baseline[key][j:j+1])
            assert torch.equal(independent,safe[j:j+1])
    invalid=safe.clone()
    invalid[:,3,:,172:210]+=100.
    with pytest.raises(ArithmeticError):
        study.certify(x,y,invalid)
    assert study.START%128==study.END%128==study.LENGTH%128==0
    assert study.DIAGNOSTIC_END<study.END<study.LENGTH


def test_diagnostics_use_three_seconds_and_common_grid():
    from stemgenrt import pair_protection_evaluation as study
    length = study.END-study.START
    ones = torch.ones(1,4,2,length)
    both = torch.ones(1,4,3)*88200.
    details = study.details(ones.double(),both)
    assert details.shape==(1,19)
    assert not torch.count_nonzero(details[:,:16])
    ones[...,study.DIAGNOSTIC_END-study.START:]=1000
    assert torch.equal(study.details(ones.double(),both),details)


def test_an_invisible_increase_in_the_silence_bound_rejects_the_entire_hop():
    # The extra term is nonzero as a rational number, even when rounding
    # the squared norm to binary64 produces exactly 1.0 in either ordering.
    y = torch.zeros(1,4,2,2,128)
    y[...,0,62] = 1.
    z = y.clone()
    z[:,0,0,1,64] = 2.**-30
    z[:,1,0,0,62] = .75
    z[:,:,1] *= .75
    dry = torch.zeros_like(y[:,:1])
    assert algorithm.safe(z,y,dry).all()
    assert not algorithm.inward(z,y,dry).all()
    out = algorithm.return_certified(z,y,dry)
    assert torch.equal(out[:,:,0],y[:,:,0])
    assert torch.equal(out[:,:,1],z[:,:,1])


def test_an_invisible_increase_only_in_the_dry_distance_is_not_safe():
    y = torch.zeros(1,4,1,2,128)
    x = torch.zeros(1,1,1,2,128)
    y[...,1,34] = x[...,1,34] = 2.**-30
    x[...,0,18] = 1.
    z = torch.zeros_like(y)
    assert (algorithm.energy(z)<algorithm.energy(y)).all()
    assert algorithm.safe(z,y,x).all()
    assert not algorithm.inward(z,y,x).any()
    assert torch.equal(algorithm.return_certified(z,y,x),y)
    assert algorithm.inward(y,y,x).all()


@pytest.mark.parametrize("scale", [2.**-59,1.,2.**52])
def test_changed_hops_must_have_a_strict_margin_in_each_reduction_order(scale):
    x,base,proposal = (v*scale for v in example(4096))
    result = algorithm.protect(x,base,proposal)
    def prepare(t):
        return t.double().unflatten(-1,(-1,128)).transpose(-2,-3)
    a,b,mix = prepare(base), prepare(result), prepare(x)[:,None]
    change = (a!=b).any(-1).any(-1)
    assert change.any()
    for anchor in (0.,mix):
        for axes in ((-1,-1),(-2,-1)):
            old,new = [(t-anchor).square().sum(axes[0]).sum(axes[1]) for t in (a,b)]
            assert (new[change]<old[change]*(1.-2.**-38)).all()
            assert torch.equal(new[~change],old[~change])
