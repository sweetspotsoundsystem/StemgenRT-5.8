"""Synthetic filter and message routing checks. No training data or updates."""
import pytest
import torch

from stemgenrt import atom_remix as m, atom_remix_data as data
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
        net = m.AtomRemix(arm)
        with torch.no_grad():
            net.atoms.add_(torch.randn_like(net.atoms)*.04)
        for output in (*net.filters,*net.static,net.adjust):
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
    model = m.AtomRemix(arm)
    info = m.inspect_adapter(model,arm)
    assert info["parameters"]==248288 and info["additional_state_floats"]==2480
    assert info["added_dense_macs_per_hop"]==734080
    assert info["transform_macs"]==202752 and info["modulation_macs"]==156672
    assert info["routing_macs"]==13824 and not info["lookahead_added_samples"]
    assert info["learn_analysis"]==(arm!="cosine") and info["learn_synthesis"]
    assert len(list(model.parameters()))==35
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
    release = m.StreamingRemix(peers,m.AtomRemix(arm))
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
            m.AtomRemix("future")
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
    from stemgenrt import atom_remix_evaluation as play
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


@pytest.mark.parametrize("position",range(128))
def test_every_sample_reconstructed_in_cosine_frame(position):
    x = torch.zeros(1,8,2,128)
    x[...,position]=torch.arange(16,dtype=torch.float32).reshape(1,8,2)*.125-1.
    basis,w=m.cosine_basis(),m.sine_window()
    matrix=m.analyze(x,basis,w)
    assert matrix.shape==(1,9,32,8,2)
    assert (matrix.square().sum((0,2,3,4))>0.).sum()==2
    torch.testing.assert_close(m.synthesize(matrix,basis,w),x,atol=1.e-6,rtol=2.e-6)


def test_window_energy_and_basis():
    bank=m.cosine_basis()
    torch.testing.assert_close(bank@bank.T,torch.eye(32),rtol=2.e-6,atol=4.e-7)
    w=m.sine_window()
    torch.testing.assert_close(w[:16].square()+w[16:].square(),torch.ones(16))
    assert torch.equal(m.edge(),m.edge().flip(0))
    assert not m.edge()[0] and torch.all(m.edge()[8:-8]==1.)


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("batch",[1,7])
def test_one_transform_per_hop(arm,batch):
    net=adapter(arm)
    dry,raw,bands=mock(batch,5)
    _,context,gate=net.estimate(bands,dry,raw)
    x=m.frames(raw).reshape(-1,8,2,128)
    h,g=context.reshape(-1,3,96),gate.reshape(-1,3)
    first=net.motion(x,h,g)
    changed=x.clone()
    changed[1:]=0.
    assert torch.equal(first[0],net.motion(changed,h,g)[0])
    assert not net.motion(changed,h,g)[1:].any()
    assert not first[...,0].any() and not first[...,-1].any()
    assert torch.isfinite(first).all() and first.abs().max()>0.


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("scale",[0.,1.e-12,1.e-7,1.e-4,.017,1.,2.,35.])
@pytest.mark.parametrize("toggle",["polarity","stereo","independent"])
def test_motion_symmetries(arm,scale,toggle):
    net=adapter(arm)
    dry,raw,bands=mock(2,4)
    _,h,g=net.estimate(bands,dry,raw)
    x=m.frames(raw).reshape(-1,8,2,128)*scale
    h,g=h.reshape(-1,3,96),g.reshape(-1,3)
    change=net.motion(x,h,g)
    assert torch.isfinite(change).all()
    if toggle=="polarity":
        assert torch.equal(change,-net.motion(-x,h,g))
    if toggle=="stereo":
        assert torch.equal(change,net.motion(x.flip(2),h,g).flip(2))
    if toggle=="independent":
        pieces=[net.motion(q[None],c[None],r[None]) for q,c,r in zip(x,h,g,strict=True)]
        torch.testing.assert_close(change,torch.cat(pieces),rtol=2.e-5,atol=2.e-6*max(1.,scale))


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("role",range(3))
def test_motion_respects_gate(arm,role):
    net=adapter(arm)
    dry,raw,bands=mock(2,1)
    _,h,g=net.estimate(bands,dry,raw)
    before=net.motion(raw,h[:,0],g[:,0])
    g[...,role]=0.
    after=net.motion(raw,h[:,0],g[:,0])
    assert before[:,role].abs().max()>0 and not after[:,role].any()
    assert all(torch.equal(before[:,i],after[:,i]) for i in range(3) if i!=role)


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("changed",range(3))
def test_motion_feature_routing(arm,changed):
    net=adapter(arm)
    dry,raw,bands=mock(4,1)
    def delta(hidden):
        _,context,g=net.estimate(hidden,dry,raw)
        return net.motion(raw,context[:,0],g[:,0])
    before=delta(bands)
    after=delta(tuple(v if i!=changed else v*0. for i,v in enumerate(bands)))
    for i in range(3):
        assert torch.equal(before[:,i],after[:,i])==(arm=="local" and i!=changed)


@pytest.mark.parametrize("arm",m.ARMS)
def test_basis_and_neutral_parameters(arm):
    net=adapter(arm)
    a,b=net.basis()
    assert torch.equal(a,b)==(arm!="cosine")
    assert torch.equal(a,m.cosine_basis())==(arm=="cosine")
    torch.testing.assert_close(b.square().sum(-1),torch.ones(32))
    new=m.AtomRemix(arm)
    assert not new.adjust.weight.any() and not new.adjust.bias.any()
    assert not any(t.weight.any() or t.bias.any() for t in new.static)


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("neutral",[False,True])
def test_path_is_differentiable_without_an_update(arm,neutral):
    net=m.AtomRemix(arm) if neutral else adapter(arm).requires_grad_(True)
    dry,raw,bands=mock(3,5)
    y=m.mix(net,bands,dry,raw,*net.initial(3))[0]
    scalar=y[:,:3].square().sum()
    gradient=torch.autograd.grad(scalar,tuple(net.parameters()))
    assert all(torch.isfinite(g).all() for g in gradient)
    assert any(g.abs().max()>0 for g in gradient)
    assert all(t.grad is None for t in net.parameters())


@pytest.mark.parametrize("fault",["n","width","shape","dtype","context","gate","carrier"])
def test_motion_rejects_unaligned_output(fault):
    net=adapter("joint")
    dry,x,bands=mock(3,1)
    _,h,g=net.estimate(bands,dry,x)
    h,g=h[:,0],g[:,0]
    if fault=="n":x=x[:0]
    if fault=="width":x=x[...,:100]
    if fault=="shape":x=x[None]
    if fault=="dtype":x=x.double()
    if fault=="context":h=h[...,:32]
    if fault=="gate":g=g[:1]
    if fault=="carrier":x=x[:,:7]
    with pytest.raises(ValueError):
        net.motion(x,h,g)


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("buffer",["cosines","edge","smooth","window","scale","atoms"])
def test_corrupt_constants_or_parameters(arm,buffer):
    net=adapter(arm)
    getattr(net,buffer).fill_(float("nan"))
    with pytest.raises(ValueError):
        m.inspect_adapter(net,arm)
