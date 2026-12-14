"""Check all paths on initialized models and synthetic tensors. No fitting."""
import pytest
import torch

from stemgenrt import mask_competition as link, specialist_exchange_stream as stream
from stemgenrt.specialist import SpecialistSeparator
from stemgenrt.banded import BandSeparator


@pytest.fixture(scope="module")
def peers():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        p = {k:SpecialistSeparator(source=k) for k in ("drums","bass")}
        p["vocals"] = BandSeparator()
        for m in p.values():
            m.eval().requires_grad_(False)
        stream.verify(p)
        return p


def nonzero(arm):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(209)
        model = link.Competition(arm)
        for layer in model.update:
            torch.nn.init.normal_(layer.weight,std=.12)
        return model


@pytest.mark.parametrize("arm",link.ARMS)
def test_zero_adapters_reproduce_each_frozen_state(arm,peers):
    probe = link.Competition(arm)
    info = link.inspect_adapter(probe,arm)
    assert info["parameters"]==2412 and info["lookahead_added_samples"]==0
    assert info["added_dense_macs_per_hop"]==689472
    x = torch.randn((2,2,640),generator=torch.Generator().manual_seed(5))
    gold = [m.render(x) for m in peers.values()]
    state = stream.begin(peers,2,probe)
    y,t = link.render(peers,probe,x,state)
    assert len(t)==len(state)==13
    for i,w in enumerate(gold):
        assert torch.equal(y[:,i],w.deployed[:,0])
    expected = [v for r in gold for v in r.state]
    assert all(torch.equal(g,e) for g,e in zip(t[:13],expected,strict=True))
    assert torch.equal(y[:,3],gold[0].delayed_mixture-((y[:,0]+y[:,1])+y[:,2]))


def probe_inputs(n=4):
    gen = torch.Generator().manual_seed(130)
    masks = tuple(torch.randn(2,n,513,4,generator=gen) for _ in range(3))
    cues = torch.randn(2,n,513,4,generator=gen)
    return masks,cues


@pytest.mark.parametrize("arm",link.ARMS)
@pytest.mark.parametrize("src",range(3))
@pytest.mark.parametrize("dst",range(3))
@pytest.mark.parametrize("bin_",[0,9,512])
def test_information_moves_only_inside_its_bin(arm,src,dst,bin_):
    a = nonzero(arm)
    masks,cues = probe_inputs()
    before = a(masks,cues)[dst]
    masks[src][1,2,bin_] += 3.
    after = a(masks,cues)[dst]
    difference = torch.nonzero((after!=before).any(-1))
    expected = [[1,2,bin_]] if src==dst or arm!="local" else []
    assert difference.tolist()==expected


@pytest.mark.parametrize("arm",link.ARMS)
def test_gradients_only_on_the_readout(arm,peers):
    a = nonzero(arm)
    x = torch.randn(2,2,1280)
    y,states = link.render(peers,a,x,stream.begin(peers,2))
    assert torch.equal(y[:,3,:,128:],x[...,:-128]-((y[:,0]+y[:,1])+y[:,2])[...,128:])
    y.square().mean().backward()
    assert len(states)==13
    assert len(list(a.parameters()))==21
    assert all(v.grad is not None and torch.isfinite(v.grad).all() and v.grad.abs().sum()>0 for v in a.parameters())
    assert not any(v.grad is not None for p in peers.values() for v in p.parameters())


@pytest.mark.parametrize("arm",link.ARMS)
@pytest.mark.parametrize("boundary",[0,1,127,128,129,1024])
def test_no_future_hops_and_exact_restart(peers,arm,boundary):
    model = link.StreamingCompetition(peers,nonzero(arm))
    x = torch.randn(1,2,2048)
    n = (boundary//128+1)*128
    y = x.clone()
    y[...,n:] = -1.
    a = model.separate(x,128)
    b = model.separate(y,128)
    assert torch.equal(a[...,:n-128],b[...,:n-128])
    out,state = model(x[...,:n])
    saved = [v.clone() for v in state]
    left,first = model(x[...,n:],*state)
    right,second = model(x[...,n:],*saved)
    assert torch.equal(left,right) and all(torch.equal(u,v) for u,v in zip(first,second,strict=True))
    torch.testing.assert_close(a,model.separate(x,256),atol=3.e-6,rtol=2.e-5)
    assert out.shape==(1,4,2,n)


@pytest.mark.parametrize("side",[0,1])
@pytest.mark.parametrize("value",[0.,1.])
def test_exact_identity_on_one_side_without_muting_the_other(side,value):
    m = torch.full((1,1,513,4),.23)
    m[...,2*side:2*side+2] = torch.tensor((value,0.))
    raw = torch.full_like(m,1.e4)
    guarded = link.correct(m,raw,True)
    diff = (guarded-m).reshape(1,1,513,2,2)
    assert not torch.count_nonzero(diff[...,side,:])
    assert torch.all(diff[...,1-side,:]>0)
    assert torch.all(link.correct(m,raw,False)>m)


def test_complex_bound_and_layout():
    masks,_ = probe_inputs()
    for a,b in zip(masks,link.vectors(link.tensors(masks)),strict=True):
        assert torch.equal(a,b)
        raw = 10.*torch.randn_like(a)
        gap = (link.correct(a,raw,True)-a).reshape(*a.shape[:-1],2,2)
        assert torch.all(gap.norm(dim=-1,keepdim=True)<=link.radius(a)*(.25*2**.5)+5.e-7)
    full = link.tensors(masks)[1]
    assert full.shape==(2,4,1,2,513,2)
    assert torch.equal(full[:,:,0,1,:,0],masks[1][...,2])


def test_stereo_cues_match_both_implementations():
    x = torch.randn(3,2,4,513,dtype=torch.complex64)
    x[0] = 0.
    x[1,1] = x[1,0]
    x[2,1] = -x[2,0]
    cues = link.stereo(x)
    assert cues.shape==(3,4,513,4) and torch.isfinite(cues).all()
    assert torch.equal(cues,link.stereo(torch.view_as_real(x),export=True))
    assert not torch.count_nonzero(cues[0,...,2:])
    assert cues[1,...,2].mean()>.99 and cues[2,...,2].mean()<-.99
    assert not torch.count_nonzero(cues[...,3])


@pytest.mark.parametrize("bad",["variant","index","wrong_shape","differentiable","weights","dtype"])
def test_invalid_readout_is_rejected(bad):
    m,c = probe_inputs()
    a = nonzero("joint")
    with pytest.raises(ValueError),torch.no_grad():
        if bad=="variant":
            link.Competition("future")
        elif bad=="index":
            a.index[17]+=1
            link.inspect_adapter(a,"joint")
        elif bad=="weights":
            a.update[0].weight[2,1]=float("inf")
            link.inspect_adapter(a,"joint")
        elif bad=="wrong_shape":
            a(m[:2],c)
        elif bad=="differentiable":
            a(m,c.requires_grad_())
        else:
            a(m,c.double())
