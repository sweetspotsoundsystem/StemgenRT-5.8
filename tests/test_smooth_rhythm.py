"""Synthetic tests of the fixed smooth basis, the physical host step and screening rule."""
import copy

import pytest
import torch

from stemgenrt import pair_protection as guard, pair_protection_evaluation as baseline, rhythm_sum as rhythm
from stemgenrt import smooth_rhythm as smooth, smooth_rhythm_evaluation as trial


def examples(n, batch=1):
    g = torch.Generator().manual_seed(466)
    mix = .1*torch.randn(batch,2,n,generator=g)
    base = rhythm.pack(mix,*torch.randn(3,batch,2,n,generator=g)*.12)
    peer = torch.randn(base.shape,generator=g)*.1
    raw = rhythm.pack(mix,peer[:,0],peer[:,1],base[:,2])
    return mix,base,peer,raw


def test_basis_is_a_fixed_stereo_isometry_with_zero_endpoints():
    q = smooth.basis("cpu")
    assert q.shape==(128,4) and q.dtype==torch.float64
    assert not q[[0,-1]].count_nonzero()
    assert torch.equal(q,smooth.basis("cpu"))
    torch.testing.assert_close(q.T@q,torch.eye(4,dtype=q.dtype),atol=2.e-14,rtol=0)
    x,b,_,z = examples(128,5)
    old = b[:,1].double()
    u = smooth.low_change(x,old,b[:,3],z[:,1].double()-old,q)
    assert u.count_nonzero()
    torch.testing.assert_close((u@q)@q.T,u,atol=1.e-14,rtol=0.)
    energy = lambda y:y.square().sum((-2,-1))
    for start,v in ((old,u),(b[:,3].double(),-u)):
        for target in (0.,x.double()):
            a = start-target
            diff = energy(a+v)-energy(a)
            torch.testing.assert_close(diff,energy((a+v)@q)-energy(a@q),atol=1.e-13,rtol=0.)
            assert (diff<=1.e-13).all()


@pytest.mark.parametrize("offset,n",[(0,1),(0,8),(73,55),(2,250),(127,2),(0,128),(0,128*9+49),(81,1789)])
def test_partial_hops_and_float_boundaries(offset,n):
    mix,base,_,raw = examples(n,2)
    final = smooth.protect(mix,base,raw,offset=offset)
    assert torch.equal(final[:,2],base[:,2])
    assert torch.equal(final[:,3],mix-((final[:,0]+final[:,1])+final[:,2]))
    matches = []
    for origin in range(-offset,n,128):
        a,b = max(0,origin),min(origin+128,n)
        x,y,target = mix[...,a:b],base[...,a:b],final[...,a:b]
        assert torch.equal(target[...,[0,-1]],y[...,[0,-1]])
        assert guard.inward(target,y,x[:,None]).all()
        if b-a<128:
            assert torch.equal(target[:,1],y[:,1])
        matches.append(smooth.protect(x,y,raw[...,a:b],offset=offset if a==0 else 0))
    assert torch.equal(final,torch.cat(matches,-1))


def test_silence_and_identical_proposal_are_fixed_points():
    x,b,_,z = examples(128*7)
    assert torch.equal(smooth.protect(x,b,b),b)
    silent = b*0.
    silent[:,:2] = z[:,:2]
    assert torch.equal(smooth.protect(x*0.,b*0.,silent),b*0.)
    y = torch.zeros_like(b)
    y[:,1] = x
    assert torch.equal(smooth.protect(x,y,y),y)
    with pytest.raises(ValueError):
        smooth.protect(x,b,z,mode="unknown")
    with pytest.raises(ValueError):
        smooth.protect(x,b,z+1.)
    with pytest.raises(ValueError):
        smooth.protect(x,b,z*float("nan"))


def test_same_drum_treatment_and_original_control():
    mix,base,peer,_ = examples(128*19)
    results = trial.proposals(mix,base,peer)
    old = baseline.proposals(mix,base,peer)
    assert set(results)==set(trial.CANDIDATES)
    assert torch.equal(results["sum"],old["sum"])
    assert torch.equal(results["safe_standard"],old["safe_sum"])
    assert torch.equal(results["safe_drums"][:,1],base[:,1])
    for key,output in results.items():
        if key.startswith("safe_"):
            assert baseline.certify(mix,base,output)==19*8
        if key in ("safe_smooth","safe_hybrid","safe_unfiltered"):
            delta = (output[:,1].double()-base[:,1].double()).unflatten(-1,(-1,128))
            q = smooth.basis("cpu")
            assert delta.count_nonzero()
            torch.testing.assert_close((delta@q)@q.T,delta,atol=6.e-8,rtol=0.)


def test_matched_natural_measurement_and_physical_absence():
    x,y,j,_ = examples(trial.LENGTH)
    assert trial.DIAGNOSTIC_END<=trial.END and (trial.END-trial.START)%128==0
    assert x.size(-1)==196608
    err = (y-j)[...,trial.START:].double()
    refs = trial.metrics.power(trial.metrics.one_second(j[...,trial.START:trial.DIAGNOSTIC_END]))
    assert baseline.details(err,refs).shape==(1,19)
    media = dict(zip(trial.metrics.ROLES,y[0],strict=True),mixture=x[0])
    dry,targets = trial.metrics.intervention(media,"bass_absent")
    assert torch.equal(dry,x[0]-y[0,1]) and not targets[1].count_nonzero()


@pytest.mark.parametrize("metric",["bass_high","bass_interior","bass_low","drums","bass","other","four_stems",
                                  "other_absent","contrast","retention"])
def test_both_quality_and_artifact_guards_are_required(metric):
    row = {k:dict(n=31,mean=.08,worst=.0,lower=.02) for k in
           (*trial.metrics.KINDS,*trial.metrics.ROLES,"four_stems","bass_low","bass_high","bass_interior")}
    row["vocals"]["mean"] = 0.
    key = "three_safe_smooth"
    table = {key:row,"three_safe_standard":copy.deepcopy(row)}
    extra = {key:dict(against_standard=dict(bass_high=dict(n=26,lower=.005)))}
    assert trial.qualifies(table,extra,key,"three")
    if metric=="retention":
        table["three_safe_standard"]["four_stems"]["mean"] = .11
    elif metric=="contrast":
        extra[key]["against_standard"]["bass_high"]["lower"] = 0.
    elif metric=="other_absent":
        row[metric]["worst"] = -1.e-8
    else:
        row[metric]["mean"] = -.101
    assert not trial.qualifies(table,extra,key,"three")
