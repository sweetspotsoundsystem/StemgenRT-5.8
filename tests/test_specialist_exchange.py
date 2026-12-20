"""Check all paths on initialized models and synthetic tensors. No fitting."""
import pytest
import torch

from stemgenrt import specialist_exchange as link, specialist_exchange_stream as stream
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
        model = link.Exchange(arm)
        for layer in model.update:
            torch.nn.init.normal_(layer.weight,std=.12)
        return model


def latent(n=4):
    gen = torch.Generator().manual_seed(343)
    return tuple(torch.randn(2,n,b,w,generator=gen) for b,w in zip(link.BANDS,link.WIDTHS))


@pytest.mark.parametrize("arm",link.ARMS)
def test_zero_adapters_reproduce_each_frozen_state(arm,peers):
    probe = link.Exchange(arm)
    info = link.inspect_adapter(probe,arm)
    assert info["parameters"]==28704 and info["lookahead_added_samples"]==0
    assert info["added_dense_macs_per_hop"]==(503552 if arm=="local" else 514432)
    x = torch.randn((2,2,640),generator=torch.Generator().manual_seed(5))
    gold = [m.render(x) for m in peers.values()]
    state = stream.begin(peers,2,probe)
    y,t = stream.render(peers,probe,x,state)
    assert len(t)==len(state)==13+int(arm=="previous")
    for i,w in enumerate(gold):
        assert torch.equal(y[:,i],w.deployed[:,0])
    expected = [v for r in gold for v in r.state]
    assert all(torch.equal(g,e) for g,e in zip(t[:13],expected,strict=True))
    assert torch.equal(y[:,3],gold[0].delayed_mixture-((y[:,0]+y[:,1])+y[:,2]))


@pytest.mark.parametrize("src",range(3))
@pytest.mark.parametrize("dst",range(3))
def test_frequency_mapping_conserves_each_bin(src,dst):
    x,y = link.EDGES[src],link.EDGES[dst]
    matrix = link.overlap(x,y).double()
    assert torch.all(matrix>=0)
    torch.testing.assert_close(matrix.sum(1),torch.ones(len(y)-1,dtype=torch.float64),atol=1.e-7,rtol=0.)
    a,b = (torch.tensor(v,dtype=torch.float64).diff() for v in (x,y))
    torch.testing.assert_close(b@matrix,a,atol=5.e-6,rtol=1.e-7)
    for row in range(len(y)-1):
        for col in range(len(x)-1):
            count = len(set(range(y[row],y[row+1])).intersection(range(x[col],x[col+1])))
            assert float(matrix[row,col])==pytest.approx(count/(y[row+1]-y[row]))


@pytest.mark.parametrize("v",[(0,512),(1,513),(0,1,1,513),(0,),(-1,513),(0,True,513),(0,514,513)])
def test_invalid_partitions(v):
    with pytest.raises(ValueError):
        link.overlap(v,link.EDGES[0])
    with pytest.raises(ValueError):
        link.overlap(link.EDGES[1],v)


@pytest.mark.parametrize("arm",link.ARMS)
@pytest.mark.parametrize("src",range(3))
@pytest.mark.parametrize("dst",range(3))
def test_only_the_registered_information_reaches_each_destination(arm,src,dst):
    x = latent()
    changed = [t.clone() for t in x]
    changed[src][:,1].add_(.5)
    adapter = nonzero(arm)
    a,_ = adapter(x,adapter.initial(2))
    b,_ = adapter(changed,adapter.initial(2))
    observed = (a[dst]!=b[dst]).any((0,2,3)).nonzero().flatten().tolist()
    expected = [1] if src==dst or arm=="current" else [2] if arm=="previous" else []
    assert observed==expected


@pytest.mark.parametrize("arm",link.ARMS)
def test_continuous_history_and_no_lookahead(arm,peers):
    m = stream.StreamingExchange(peers,nonzero(arm))
    g = torch.Generator().manual_seed(11)
    x = torch.randn(1,2,11*128,generator=g)
    original,state = m(x)
    altered = x.clone()
    altered[...,640:] *= -4
    assert torch.equal(original[...,:640],m(altered)[0][...,:640])
    a,t = m(x[...,:640])
    b,u = m(x[...,640:],*t)
    z,v = m(x[...,640:],*[r.clone() for r in t])
    assert torch.equal(b,z) and all(torch.equal(r,s) for r,s in zip(u,v,strict=True))
    torch.testing.assert_close(torch.cat((a,b),-1),original,atol=2.e-5,rtol=2.e-4)
    for r,s in zip(state,u,strict=True):
        torch.testing.assert_close(r,s,atol=2.e-5,rtol=2.e-4)
    assert all(t.shape==v.shape for t,v in zip(state,m.initial_state(1),strict=True))


@pytest.mark.parametrize("arm",link.ARMS)
@pytest.mark.parametrize("n",[1,127,128,129,512,701,1409])
def test_last_partial_frame_and_exact_residual(arm,n,peers):
    m = stream.StreamingExchange(peers,nonzero(arm))
    x = torch.randn(1,2,n,generator=torch.Generator().manual_seed(n))
    y = m.separate(x,block=384)
    assert y.shape==(1,4,2,n)
    assert torch.equal(y[:,3],x-((y[:,0]+y[:,1])+y[:,2]))
    torch.testing.assert_close(y,m.separate(x,block=128),atol=2.e-5,rtol=2.e-4)


@pytest.mark.parametrize("arm",link.ARMS)
def test_nonzero_paths_and_decoder_gradients(arm,peers):
    adapter = nonzero(arm)
    with torch.no_grad():
        expanded,_ = adapter(latent(),adapter.initial(2))
    for role,t in zip(link.SOURCES,expanded,strict=True):
        a,b = (t.clone().requires_grad_() for _ in range(2))
        core = peers[role].backbone
        standard = core.decode_masks(a)
        efficient = stream.mask_train(core,b)
        torch.testing.assert_close(efficient,standard,rtol=1.e-4,atol=1.e-6)
        for i in (standard,efficient):
            i.square().mean().backward()
        torch.testing.assert_close(a.grad,b.grad,rtol=1.e-4,atol=1.e-8)
    x = torch.randn(1,2,512)
    y,_ = stream.render(peers,adapter,x,stream.begin(peers,1,adapter))
    y.square().mean().backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() and t.grad.abs().max()>0 for t in adapter.parameters())
    assert all(x.grad is None for m in peers.values() for x in m.parameters())


@pytest.mark.parametrize("arm",link.ARMS)
def test_bad_messages_and_states(arm,peers):
    a = nonzero(arm)
    with pytest.raises(ValueError):
        a(latent(),None if arm=="previous" else torch.zeros(2,1,57,16))
    for x in ((),latent()[:2],latent()[::-1][:2],tuple(t.double() for t in latent())):
        with pytest.raises(ValueError):
            a(x,a.initial(2))
    x = torch.zeros(1,2,128)
    state = stream.begin(peers,1,a)
    for s in (state[:-1],(state[0]+1,*state[1:])):
        with pytest.raises(ValueError):
            stream.render(peers,a,x,s)
    for bad in (x.double(),x[...,:5],x[:,:1]):
        with pytest.raises(ValueError):
            stream.render(peers,a,bad,state)
    with torch.no_grad():
        a.to_bass[1,0] += 1
    with pytest.raises(ValueError):
        link.inspect_adapter(a,arm)


def test_same_initialization_and_capacity():
    a,b,c = map(nonzero,link.ARMS)
    assert all(torch.equal(x,y) and torch.equal(x,z) for x,y,z in
               zip(a.parameters(),b.parameters(),c.parameters(),strict=True))
    with pytest.raises(ValueError):
        link.Exchange("future")
