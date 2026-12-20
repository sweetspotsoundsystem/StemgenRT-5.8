"""Analytic inputs and derivatives only. Never step an optimizer."""
import copy
import pytest
import torch

from stemgenrt import stem_response as task
from stemgenrt import recurrent_screen as core
from stemgenrt import band_state_remix as model
from stemgenrt.specialist import SpecialistSeparator
from stemgenrt.banded import BandSeparator


def example(n=256):
    g = torch.Generator().manual_seed(712)
    truth = .03*torch.randn(4,4,2,n,generator=g)
    dry = truth.sum(1)+.007*torch.randn(4,2,n,generator=g)
    return dry,truth


@pytest.mark.parametrize("name",task.SOURCES)
@pytest.mark.parametrize("cycle",[0,34])
@pytest.mark.parametrize("n",[128,384,1024])
def test_one_stem_changes_on_each_passage(name,cycle,n):
    dry,target = example(n)
    old = dry.clone(),target.clone()
    roles = task.route(4*cycle+task.SOURCES.index(name)+1)
    audio,d = task.paired(dry,target,roles)
    assert roles[0]==task.SOURCES.index(name)
    assert roles[1]==(roles[0]+2)%4
    assert audio.shape==(6,2,n) and torch.equal(audio[:4],dry)
    for i,j in enumerate(roles):
        assert torch.equal(d[i,j],target[2*i,j]*.5)
        assert not d[i,torch.arange(4)!=j].any()
        assert torch.equal(audio[4+i],dry[2*i]-.5*target[2*i,j])
    torch.testing.assert_close(audio[4:]-(target[::2]-d).sum(1),dry[::2]-target[::2].sum(1),
                               atol=3.e-8,rtol=1.e-5)
    assert torch.equal(dry,old[0]) and torch.equal(target,old[1])
    oracle = torch.cat((target,target[::2]-d))
    for k in task.ARMS:assert task.additional(oracle,target,dry,d,k)==0


@pytest.mark.parametrize("bad",[None,0,1.,False,True,-1,141,"bass_solo","one"])
def test_route_no_implicit_defaults(bad):
    with pytest.raises(ValueError):task.route(bad)


@pytest.mark.parametrize("indices",[None,(),(0,0),(-1,1),(2,4),(True,3),[0,2],(1,3,2),(1.,3)])
def test_reject_unknown_assignment(indices):
    with pytest.raises(ValueError):task.paired(*example(),indices)


@pytest.mark.parametrize("source",task.SOURCES)
def test_invariance_and_wrong_receiver(source):
    x,t = example()
    j = task.SOURCES.index(source)
    _,delta = task.paired(x,t,(j,(j+2)%4))
    expected = torch.cat((t,t[::2]-delta))
    fixed = torch.zeros_like(expected)
    fixed[:,1] = .001
    fixed[:,2] = -.001
    a = task.additional(expected+fixed,t,x,delta,"response")
    b = task.additional(expected+fixed,t,x,delta,"direct")
    assert 0<=a<=1.e-12 and b>0.
    wrong = torch.cat((t,t[::2]-delta.roll(1,1)))
    # The total waveform still matches. The entire movement went to the wrong stem.
    torch.testing.assert_close(wrong.sum(1),expected.sum(1))
    assert task.additional(wrong,t,x,delta,"response")>b


@pytest.mark.parametrize("dtype",[torch.float32,torch.float64])
@pytest.mark.parametrize("n",[1,257,4096])
@pytest.mark.parametrize("sign",[1.,-1.,0.])
def test_exact_cross_term_and_both_gradients(dtype,n,sign):
    x = torch.linspace(-1.,1.,16*n,dtype=dtype).view(2,4,2,n).requires_grad_()
    y = (sign*x.detach().clone()).requires_grad_()
    w = torch.tensor([2.,.3],dtype=dtype)
    direct = task.quadratic(x,y,w,"direct")
    result = task.quadratic(x,y,w,"response")
    cross = ((x*y).sum(1).mean((-1,-2))*w).mean()
    torch.testing.assert_close(result,direct-cross)
    a,b = torch.autograd.grad(result,(x,y))
    torch.testing.assert_close(a,w[:,None,None,None]*(x-y)/(4*n))
    assert torch.equal(a,-b) and torch.isfinite(a).all()
    if sign==1.:assert result==0 and not a.any()


@pytest.mark.parametrize("k",task.ARMS)
@pytest.mark.parametrize("level",[0.,1.e-9,.00001,.03,1.])
def test_gain_and_inactive(k,level):
    x,t = example()
    _,delta = task.paired(x,t,(0,2))
    d = delta*level
    w = task.weights(x[::2],d)
    if level<=1.e-5:assert not w.any()
    if level==1.:assert (w>0).all()
    a = t[::2].clone()
    a.requires_grad_()
    val = task.quadratic(a,torch.zeros_like(a),w,k)
    grad, = torch.autograd.grad(val,a)
    assert torch.isfinite(val) and torch.isfinite(grad).all()
    if not w.any():assert not grad.any() and val==0
    if level==1.:
        for f in [.125,8.]:
            v = task.quadratic(a*f,torch.zeros_like(a),task.weights(x[::2]*f,d*f),k)
            torch.testing.assert_close(v,val)


def test_silent_member_cannot_change_scaling_of_its_neighbour():
    dry,t = example()
    _,delta = task.paired(dry,t,(2,0))
    before = task.weights(dry[::2],delta)
    dry[0].zero_()
    delta[0].zero_()
    after = task.weights(dry[::2],delta)
    assert after[0]==0 and after[1]==before[1]>0


@pytest.fixture(scope="module")
def system():
    with torch.random.fork_rng(devices=[]),torch.no_grad():
        torch.manual_seed(294)
        peers = {k:SpecialistSeparator(source=k).eval() for k in ("drums","bass")}
        peers["vocals"] = BandSeparator().eval()
        for m in peers.values():m.requires_grad_(False)
        head = model.base.StemAttentionRemix("joint")
        head.layers[-1].weight.normal_(std=.07)
        head.projection[-1].weight.normal_(std=.01)
        return peers,head.eval().requires_grad_(False)


@pytest.mark.parametrize("arm",task.ARMS)
def test_worker_gradient_and_complete_export_input(system,arm):
    peers,seed = system
    plain = task.private(peers,seed)
    group = copy.deepcopy(plain).requires_grad_(True).train()
    assert sum(v.numel() for v in group.parameters())==task.TOTAL_VALUES
    assert all(a is not b for a,b in zip(group.parameters(),plain.parameters(),strict=True))
    x,t = example(128*21)
    x[0,:,-512:].zero_()
    t[0,:,:,-512:].zero_()
    wave,delta = task.paired(x,t,(0,2))
    rows = core.context(group["workers"],wave,1024,lambda:None)
    y = core.refine(rows,group["head"],"joint")
    loss = task.additional(y,t[...,1024:],x[...,1024:],delta[...,1024:],arm)
    grad = torch.autograd.grad(loss,list(group.parameters()))
    assert torch.isfinite(loss) and all(g.isfinite().all() for g in grad)
    assert any(g.abs().sum()>0 for g in grad)
    core.model.stream.verify(peers)
    with torch.no_grad():
        a = task.assemble(plain.eval().requires_grad_(False))
        compare = a.separate(wave,block=128)[...,1024:]
        torch.testing.assert_close(compare,y,rtol=2.e-4,atol=2.e-5)
        torch.testing.assert_close(compare.sum(1),wave[...,1024:],rtol=2.e-5,atol=2.e-6)
        assert a.algorithmic_latency_samples==255 and a.graph_alignment_samples==127
        assert task.geometry(arm)["extra_inputs"]==0 and a.peers["drums"] is not peers["drums"]
