"""Check all sixteen training responses using small synthetic stereo examples."""
import pytest
import torch

from stemgenrt import coded_masks_data as data
from stemgenrt import coded_masks_objective as obj


def views(n=2048,level=1.):
    gen = torch.Generator().manual_seed(900)
    refs = torch.randn(4,4,2,n,generator=gen)*.02
    refs[1,:,0] = 0
    dry = refs.sum(1)
    dry[0] += torch.randn(2,n,generator=gen)*.001
    # Apply gain before the sign edits, as in the training cache.
    dry,refs = dry*level,refs*level
    mix,truth = data.expand(dry[:2],refs[:2])
    return torch.cat((mix,dry[2:])),torch.cat((truth,refs[2:]))


@pytest.mark.parametrize("n",[1,17,129,256,513,1024,4410])
def test_matched_physical_input_and_fixed_residual(n):
    x,truth = views(n)
    idx = list(data.CODED)
    h = torch.tensor(data.SIGNS,dtype=torch.float32)
    assert h.tolist()==[[1,1,1,1],[1,-1,-1,1],[-1,1,-1,1],[-1,-1,1,1]]
    assert torch.equal(h.T@h,4*torch.eye(4))
    assert torch.equal(truth[idx],h[:,:,None,None]*truth[0])
    discrepancy = x[0]-truth[0].sum(0)
    for j in idx:
        torch.testing.assert_close(x[j]-truth[j].sum(0),discrepancy,atol=1.e-7,rtol=1.e-6)
    estimate = (h.T@x[idx].flatten(1)/4).reshape_as(truth[0])
    expected = truth[0].clone()
    expected[3] += discrepancy
    torch.testing.assert_close(estimate,expected,atol=1.e-7,rtol=1.e-6)
    assert torch.equal(x[[1,5,6]],truth[[1,5,6]].sum(1))


@pytest.mark.parametrize("source",range(4))
@pytest.mark.parametrize("destination",range(4))
def test_isolated_error_in_one_response(source,destination):
    e = torch.zeros(4,4,2,16)
    e[:,destination] = torch.tensor(data.SIGNS)[:,source,None,None].float()*.25
    correct = torch.zeros_like(e)
    correct[source,destination] = .25
    assert torch.equal(obj.unpack(e),correct)
    prioritized = {0:1,1:0,2:3,3:2}[destination]
    weighted,plain = obj.costs(e)
    assert plain.tolist()==[float(j==destination)/16. for j in range(4)]
    factor = (6. if source==prioritized else 1.)/2.25
    torch.testing.assert_close(weighted,plain*factor)


@pytest.mark.parametrize("seed",range(8))
def test_parseval_and_explicit_transform(seed):
    e = torch.randn(4,4,2,257,generator=torch.Generator().manual_seed(seed))
    h = torch.tensor(data.SIGNS,dtype=torch.float64)
    z = torch.einsum("rs,rdct->sdct",h,e.double())/4
    torch.testing.assert_close(obj.unpack(e),z.float(),rtol=1.e-5,atol=3.e-7)
    weighted,plain = obj.costs(e)
    torch.testing.assert_close(plain,e.square().mean((0,2,3)))
    priority = torch.ones(4,4,dtype=torch.float64)
    priority[0,1] = priority[1,0] = priority[2,3] = priority[3,2] = 6.
    goal = ((z.square().mean((2,3))*priority).sum(0)/2.25).float()
    torch.testing.assert_close(weighted,goal)
    assert not torch.allclose(weighted,plain)


@pytest.mark.parametrize("arm",["joint","uniform","local"])
@pytest.mark.parametrize("level",[0.,1.e-8,.1,1.,3.])
def test_finite_loss_and_perfect_target(arm,level):
    x,r = views(level=level)
    baseline = torch.zeros_like(r)
    q = obj.targets(baseline,r,x)
    assert all(torch.isfinite(u) and u>=0 for u in obj.objective(baseline,q,arm))
    assert all(u.item()==0. for u in obj.objective(r,q,arm))
    for k in range(7):
        altered = r.clone()
        altered[k,2,0,25] += .03
        value,music,control = obj.objective(altered,q,arm)
        assert value>0
        assert (control.item()>0)==(k in (1,6))
        assert (music.item()>0)==(k not in (1,6))
        torch.testing.assert_close(value,.8*music+.2*control)


@pytest.mark.parametrize("destination",range(4))
def test_cost_prioritizes_the_paired_output_without_changing_controls(destination):
    x,r = views()
    q = obj.targets(r,r,x)
    err = torch.zeros_like(r)
    h = torch.tensor(data.SIGNS)
    for source in range(4):
        err[list(data.CODED),destination] = h[:,source,None,None].float()*.03
        joint = obj.objective(r+err,q,"joint")
        local = obj.objective(r+err,q,"local")
        plain = obj.objective(r+err,q,"uniform")
        assert all(torch.equal(a,b) for a,b in zip(joint,local,strict=True))
        assert joint[2]==plain[2]==0.
        assert (joint[0].item()>plain[0].item())==(source==(destination^1))


@pytest.mark.parametrize("bad",["sign","mix","order","count","prediction","batch","time","grad","arm","labels","dtype"])
def test_reject_invalid_augmentation(bad):
    x,r = views()
    original = r.clone()
    with pytest.raises(ValueError):
        if bad=="sign":r[2,0].neg_()
        elif bad=="mix":x[3,1,0] += .1
        elif bad=="order":r[[3,4]]=r[[4,3]]
        elif bad=="count":original=original[:6]
        elif bad=="batch":obj.unpack(r)
        elif bad=="time":obj.unpack(r[:4,...,:0])
        elif bad=="grad":r.requires_grad_(True)
        elif bad=="labels":data.expand(x[:2],r[:2,:3])
        elif bad=="dtype":data.polarities(x[0].double(),r[0])
        q = obj.targets(original,r,x)
        if bad=="prediction":obj.objective(r[:3],q,"joint")
        if bad=="arm":obj.objective(r,q,"missing")
