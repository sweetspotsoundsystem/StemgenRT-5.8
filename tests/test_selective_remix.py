"""Synthetic filter and message routing checks. No training data or updates."""
import pytest
import torch

from stemgenrt import selective_remix as m, selective_remix_data as data
from stemgenrt import specialist_exchange_stream as stream
from stemgenrt.specialist import SpecialistSeparator
from stemgenrt.banded import BandSeparator


@pytest.fixture(scope="module")
def peers():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1401)
        result = {k:SpecialistSeparator(source=k) for k in ("drums","bass")}
        result["vocals"] = BandSeparator()
        for model in result.values():
            model.eval().requires_grad_(False)
        stream.verify(result)
        return result


def adapter(arm):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(35)
        net = m.SelectiveRemix(arm)
        for output in net.filters:
            torch.nn.init.normal_(output.weight,std=.12)
        return net.eval().requires_grad_(False)


def mock(n=3,hops=4):
    rng = torch.Generator().manual_seed(460)
    dry = torch.randn(n,2,128*hops,generator=rng)*.1
    wave = torch.randn(n,3,2,128*hops,generator=rng)*.03
    y = stream.combine(dry,wave.unbind(1))
    bands = tuple(torch.randn(n,hops,k,w,generator=rng) for k,w in zip(m.link.BANDS,m.link.WIDTHS,strict=True))
    extra = torch.randn(n,4,2,128*hops,generator=rng)*.03
    return dry,torch.cat((y,extra),dim=1),bands


@pytest.mark.parametrize("arm",m.ARMS)
def test_compute_and_initial_state(arm):
    model = m.SelectiveRemix(arm)
    info = m.inspect_adapter(model,arm)
    assert info["parameters"]==172448 and info["additional_state_floats"]==2480
    assert info["added_dense_macs_per_hop"]==(360832 if arm=="tapered" else 363904)
    assert info["guard"]==(arm!="tapered") and not info["lookahead_added_samples"]
    assert info["centres"]==([] if arm=="tapered" else ["zero","zero","dry"])
    y,filters = model.initial(3)
    assert y.shape==(3,8,2,128) and filters.shape==(3,1,2,3,72)
    assert not y.any() and not filters.any()
    dry,base,x = mock()
    assert torch.equal(m.mix(model,x,dry,base,y,filters)[0],base[:,:4])
    model.scale.zero_()
    with pytest.raises(ValueError):
        m.inspect_adapter(model,arm)


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("changed",range(3))
def test_feature_paths_are_matched(arm,changed):
    net = adapter(arm)
    dry,base,bands = mock()
    original = net(bands,dry,base)
    alternate = tuple(v if i!=changed else v*0. for i,v in enumerate(bands))
    after = net(alternate,dry,base)
    for i in range(3):
        assert torch.equal(original[:,:,:,i],after[:,:,:,i])==(arm=="local" and i!=changed)


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("role",range(4))
def test_perfect_solo_and_absent_source(arm,role):
    dry,y,bands = mock()
    net = adapter(arm)
    solo = torch.zeros_like(y)
    solo[:,role]=dry
    filters = net(bands,dry,solo)
    assert bool(filters.any()) is False
    y[:,role]=0.
    moved = net(bands,dry,y)
    if role==3:
        assert bool(moved.any()) is False
    else:
        assert bool(moved[:,:,:,role].any()) is False
    assert not m.signals(dry*0.,y*0.)[1].any()


@pytest.mark.parametrize("arm",m.ARMS)
def test_no_future_frames_and_polarity_invariance(arm):
    dry,base,x = mock()
    net = adapter(arm)
    signal = net(x,dry,base)
    assert torch.equal(signal,net(x,-dry,-base))
    alt = tuple(v.clone() for v in x)
    for v in alt:
        v[:,2:]*=-1.
    dry[...,256:]*=-1.
    assert torch.equal(signal[:,:2],net(alt,dry,base)[:,:2])
    assert torch.isfinite(signal).all()
    bound = m.limits().repeat(8)
    assert (signal.abs()<=bound).all()


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("batch",[1,2])
@pytest.mark.parametrize("hops",[1,3,13])
def test_reset_and_chunk_equivalence(arm,batch,hops,peers):
    model = m.StreamingRemix(peers,adapter(arm))
    x = mock(batch,hops)[0]
    long,state = model(x)
    assert len(state)==15
    original,ref = stream.render(peers,None,x,stream.begin(peers,batch))
    assert all(torch.equal(a,b) for a,b in zip(state[:13],ref,strict=True))
    assert torch.equal(state[13][:,:4],original[...,-128:])
    assert torch.equal(long,model(x,*model.initial_state(batch))[0])
    pieces=[]
    init = model.initial_state(batch)
    for block in x.split(128,-1):
        out,init = model(block,*init)
        pieces.append(out)
    torch.testing.assert_close(long,torch.cat(pieces,-1),atol=2.e-5,rtol=2.e-4)
    for last,check in zip(state,init,strict=True):
        torch.testing.assert_close(last,check,atol=5.e-5,rtol=4.e-4)


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("start",[128,384,512,768,2176])
@torch.no_grad()
def test_cached_training_uses_the_correct_two_histories(arm,start,peers,monkeypatch):
    monkeypatch.setattr(data.base,"BLOCK",512)
    dry,y,_ = mock(2,25)
    rows = data._cache(peers,dry,y[:,:4],start,lambda:None)
    assert rows[4].shape==(2,2,dry.size(-1)-start+128)
    assert torch.equal(rows[4][...,128:],rows[-2])
    assert torch.equal(rows[-1],y[:,:4,:,start:])
    release = m.StreamingRemix(peers,m.SelectiveRemix(arm))
    original = release.separate(dry,512)[...,start:]
    assert torch.equal(original,data.predict(peers,rows))
    chosen = adapter(arm)
    direct = m.StreamingRemix(peers,chosen).separate(dry,512)[...,start:]
    cached = data.predict(peers,rows,chosen)
    torch.testing.assert_close(direct,cached,rtol=2.e-6,atol=2.e-7)
    assert not torch.equal(original,direct)


@pytest.mark.parametrize("length",[1,2,127,128,129,193,512,515,1023])
def test_separate_tail(length,peers):
    net = m.StreamingRemix(peers,adapter("joint"))
    x = mock(1,8)[0][...,:length]
    y = net.separate(x,384)
    assert y.shape==(1,4,2,length)
    assert torch.equal(y[:,3],x-((y[:,0]+y[:,1])+y[:,2]))
    torch.testing.assert_close(y,net.separate(x,128),atol=2.e-5,rtol=2.e-4)


@pytest.mark.parametrize("fault",["state","past","filters","arm","routing","dtype","channels","missing","partial","batch"])
def test_reject_incompatible_inputs(fault,peers):
    dry,base,x = mock()
    net = adapter("joint")
    model = m.StreamingRemix(peers,net)
    states = list(model.initial_state(3))
    with pytest.raises(ValueError):
        if fault=="state":
            model(dry,*states[:-1])
        elif fault in ("past","filters"):
            idx = 13 if fault=="past" else 14
            states[idx]=states[idx][...,1:]
            model(dry,*states)
        elif fault=="arm":
            m.SelectiveRemix("future")
        elif fault=="routing":
            net.routing=m.route("local")
            m.inspect_adapter(net,"joint")
        elif fault=="dtype":
            net(x,dry.double(),base)
        elif fault=="channels":
            net(x,dry[:,:1],base)
        elif fault=="missing":
            net(x[:2],dry,base)
        elif fault=="partial":
            net(x,dry[...,:129],base)
        else:
            net.initial(0)


@pytest.mark.parametrize("hops",[1,5,16])
@torch.no_grad()
def test_shared_paths_match_independent_streaming(hops,peers):
    from stemgenrt import selective_remix_evaluation as play
    models = {k:adapter(k) for k in m.ARMS}
    state = play.begin(peers,models,1)
    dry = mock(1,hops)[0]
    heard = False
    for i,piece in enumerate((dry,-dry,dry*0.)):
        out,state = play.step(peers,models,piece,state,audit=True)
        assert tuple(out)==play.metrics.METHODS
        for k in m.ARMS:
            assert torch.equal(state[k][13][:,:4],out["release"][...,-128:])
            assert all(torch.equal(x,y) for x,y in zip(state[k][:13],state["release"],strict=True))
        if hops==1 and i==0:
            # The first emitted hop is the delayed silent prefix.
            assert not state["joint"][14].any() and not state["local"][14].any()
        if state["joint"][14].any() or state["local"][14].any():
            assert not torch.equal(state["joint"][14],state["local"][14])
            heard = True
    assert heard


@pytest.mark.parametrize("n",[1,3,7])
@pytest.mark.parametrize("scale",[1.e-10,1.e-6,1.e-3,.1,1.,12.])
@pytest.mark.parametrize("strength",[-12.,-1.,0.,.7,4.])
def test_projected_radii_and_endpoints(n,scale,strength):
    dry,base,_ = mock(2,n)
    dry = dry*scale
    original = scale*base[:,:3]
    rng = torch.Generator().manual_seed(n)
    moved = original+strength*torch.randn(original.shape,generator=rng)*scale
    bounded = m.project(dry,original,moved,m.edge_weights(),True)
    for i,(old,new) in enumerate(zip(original.unbind(1),bounded.unbind(1),strict=True)):
        ref = dry if i==2 else torch.zeros_like(dry)
        def size(v):
            return (v.double()-ref.double()).reshape(2,2,n,m.H).square().sum((1,3))
        assert (size(new)<=size(old)*10.**(.025/10.)).all()
        assert torch.equal(old[...,::128],new[...,::128])
        assert torch.equal(old[...,127::128],new[...,127::128])
    assert torch.isfinite(bounded).all()
    if strength==0.:
        assert torch.equal(bounded,original)


@pytest.mark.parametrize("role",range(3))
@pytest.mark.parametrize("level",[0.,1.,.5,2.,-1.,-3.])
@pytest.mark.parametrize("active",[True,False])
def test_known_radius_and_taper(role,level,active):
    dry,y,_ = mock(3,4)
    old = y[:,:3]
    c = m.centres(dry)
    z = old.clone()
    z[:,role] = c[:,role]+level*(old[:,role]-c[:,role])
    actual = m.project(dry,old,z,m.edge_weights(),active)
    other = [i for i in range(3) if i!=role]
    assert torch.equal(actual[:,other],old[:,other])
    expected = max(-1.,min(1.,level)) if active else level
    target = old[:,role]+m.edge_weights().repeat(4)*(expected-1.)*(old[:,role]-c[:,role])
    torch.testing.assert_close(actual[:,role],target,atol=3.e-7,rtol=1.e-5)


@pytest.mark.parametrize("weight",[0.,1.e-9,.002,1.])
@pytest.mark.parametrize("role",range(3))
def test_exact_center_and_finite_derivative(role,weight):
    dry,y,_ = mock(1,2)
    old = y[:,:3]
    old[:,role]=dry if role==2 else 0.
    adjusted = (old+weight).requires_grad_()
    protected = m.project(dry,old,adjusted,m.edge_weights(),True)
    assert torch.equal(protected[:,role],old[:,role])
    protected.square().sum().backward()
    assert torch.isfinite(adjusted.grad).all()


@pytest.mark.parametrize("active",[True,False])
@pytest.mark.parametrize("offset",[0,1,31,90,127,144,231])
def test_sign_scale_and_hop_direction(active,offset):
    dry,y,_ = mock(1,5)
    old = y[:,:3]
    proposed = y[:,1:4].contiguous()
    update = lambda a,b,c:m.project(a,b,c,m.edge_weights(),active)
    actual = update(dry,old,proposed)
    inverse = update(-dry,-old,-proposed)
    assert torch.equal(actual,-inverse)
    changed = proposed.clone()
    changed[...,offset:] *= -1.
    boundary = offset//m.H*m.H
    assert torch.equal(actual[...,:boundary],update(dry,old,changed)[...,:boundary])
    torch.testing.assert_close(actual*.75,update(.75*dry,.75*old,.75*proposed),atol=5.e-7,rtol=1.e-5)


@pytest.mark.parametrize("fault",["hop","empty","type","shape","ear","window","choice","dry"])
def test_reject_bad_projection(fault):
    x,y,_ = mock()
    y = y[:,:3]
    z = y.clone()
    w = m.edge_weights()
    active = True
    if fault=="hop":x,y,z=(a[...,:129] for a in (x,y,z))
    if fault=="empty":x,y,z=(a[:0] for a in (x,y,z))
    if fault=="type":z=z.half()
    if fault=="shape":z=z[:,1:]
    if fault=="ear":y=y[:,:,:1]
    if fault=="window":w=w[None,:]
    if fault=="choice":active=1
    if fault=="dry":x=x[:,:1]
    with pytest.raises(ValueError):
        m.project(x,y,z,w,active)


def test_taper_and_intervention_selection():
    w = m.edge_weights()
    assert torch.equal(w,w.flip(0)) and w[0]==0 and w[8]==1 and (w[8:-8]==1.).all()
    assert torch.all(w[1:9]>w[:8])
    x = mock(2,2)[0]
    c = m.centres(x)
    assert not c[:,:2].any() and torch.equal(c[:,2],x)
    net = adapter("joint")
    net.edges[:2].fill_(1.)
    with pytest.raises(ValueError):
        m.inspect_adapter(net,"joint")


def test_unbounded_taper_control_has_same_input_and_filters():
    dry,y,bands = mock(2,6)
    joint = adapter("joint")
    other = adapter("tapered")
    assert torch.equal(joint(bands,dry,y),other(bands,dry,y))
    a = m.mix(joint,bands,dry,y,*joint.initial(2))[0]
    b = m.mix(other,bands,dry,y,*other.initial(2))[0]
    assert not torch.equal(a,b)
    assert torch.equal(a[:,:3,:,::128],b[:,:3,:,::128])
    for z in (a,b):
        assert torch.equal(z[:,3],dry-((z[:,0]+z[:,1])+z[:,2]))
