"""Synthetic filter and message routing checks. No training data or updates."""
import pytest
import torch

from stemgenrt import allocation_remix as m, allocation_remix_data as data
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
        net = m.AllocationRemix(arm)
        for output in (*net.filters,net.other_filter,*net.shares):
            torch.nn.init.normal_(output.weight,std=.12)
        return net.eval().requires_grad_(False)


def mock(n=3,hops=4):
    rng = torch.Generator().manual_seed(460)
    dry = torch.randn(n,2,128*hops,generator=rng)*.1
    wave = torch.randn(n,3,2,128*hops,generator=rng)*.03
    y = stream.combine(dry,wave.unbind(1))
    bands = tuple(torch.randn(n,hops,k,w,generator=rng) for k,w in zip(m.link.BANDS,m.link.WIDTHS,strict=True))
    return dry,y,bands


@pytest.mark.parametrize("arm",m.ARMS)
def test_compute_and_initial_state(arm):
    model = m.AllocationRemix(arm)
    info = m.inspect_adapter(model,arm)
    assert info["parameters"]==158200 and info["additional_state_floats"]==1240
    assert info["added_dense_macs_per_hop"]==291328 and not info["lookahead_added_samples"]
    y,filters = model.initial(3)
    assert y.shape==(3,4,2,128) and filters.shape==(3,1,2,3,36)
    assert not y.any() and not filters.any()
    dry,base,x = mock()
    assert torch.equal(m.mix(model,x,dry,base,y,filters)[0],base)
    model.scale.zero_()
    with pytest.raises(ValueError):
        m.inspect_adapter(model,arm)


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("changed",range(3))
def test_feature_paths_are_matched(arm,changed):
    net = adapter(arm)
    dry,base,bands = mock()
    original,scores = net.proposals(bands,dry,base)
    alternate = tuple(v if i!=changed else v*0. for i,v in enumerate(bands))
    after,other_scores = net.proposals(alternate,dry,base)
    assert torch.equal(original[:,:,:,3],after[:,:,:,3])
    assert torch.any(scores!=other_scores)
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
    assert not filters.any()
    y[:,role]=0.
    moved = net(bands,dry,y)
    if role==3:
        torch.testing.assert_close(moved.sum(3),torch.zeros_like(moved[:,:,:,0]),rtol=0.,atol=2.e-7)
    else:
        assert not moved[:,:,:,role].any()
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
    bound = 3*m.limits().repeat(4)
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
    assert torch.equal(state[13],original[...,-128:])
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
    rows = data._cache(peers,dry,y,start,lambda:None)
    assert rows[4].shape==(2,2,dry.size(-1)-start+128)
    assert torch.equal(rows[4][...,128:],rows[-2])
    assert torch.equal(rows[-1],y[...,start:])
    release = m.StreamingRemix(peers,m.AllocationRemix(arm))
    original = release.separate(dry,512)[...,start:]
    assert torch.equal(original,data.predict(peers,rows))
    chosen = adapter(arm)
    direct = m.StreamingRemix(peers,chosen).separate(dry,512)[...,start:]
    cached = data.predict(peers,rows,chosen)
    assert cached.messages.shape==(2,(dry.size(-1)-start)//128-1,2,4)
    torch.testing.assert_close(direct,cached.waveform,rtol=2.e-6,atol=2.e-7)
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
            m.AllocationRemix("future")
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
    from stemgenrt import allocation_remix_evaluation as play
    models = {k:adapter(k) for k in m.ARMS}
    state = play.begin(peers,models,1)
    dry = mock(1,hops)[0]
    heard = False
    for i,piece in enumerate((dry,-dry,dry*0.)):
        out,state = play.step(peers,models,piece,state,audit=True)
        assert tuple(out)==play.metrics.METHODS
        for k in m.ARMS:
            assert torch.equal(state[k][13],out["release"][...,-128:])
            assert all(torch.equal(x,y) for x,y in zip(state[k][:13],state["release"],strict=True))
        if hops==1 and i==0:
            # The first emitted hop is the delayed silent prefix.
            assert not state["joint"][14].any() and not state["local"][14].any()
        if state["joint"][14].any() or state["local"][14].any():
            assert not torch.equal(state["joint"][14],state["local"][14])
            heard = True
    assert heard


@pytest.mark.parametrize("hops",[1,3,8])
@torch.no_grad()
def test_diagnostics_leave_playback_unchanged(peers,hops):
    from stemgenrt import allocation_remix_evaluation as play
    arms = {k:adapter(k) for k in m.ARMS}
    initial = play.begin(peers,arms,1)
    messages = {k:[] for k in m.ARMS}
    signal = mock(1,hops)[0]
    y,s = play.step(peers,arms,signal,initial)
    z,t = play.step(peers,arms,signal,initial,audit=True,messages=messages)
    for k in y:
        assert torch.equal(y[k],z[k])
        assert all(torch.equal(a,b) for a,b in zip(s[k],t[k],strict=True))
    assert all(xs[0].shape==(1,hops,2,4) for xs in messages.values())


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("hops",[2,5,11,19])
def test_cache_excludes_only_unscored_outputs(arm,hops):
    dry,y,bands = mock(2,hops+1)
    net = adapter(arm)
    rows = (*bands,y,dry,dry[...,128:],None)
    v = data.predict(None,rows,net)
    raw,q = net.exchange(bands,dry,y)
    assert torch.equal(v.messages,q[:,1:-1])
    assert torch.equal(v.waveform,m.apply_filters(dry[...,128:],y[...,128:],y[...,:128],raw,net.window))
    assert q.min()>0 and q.max()<1
    torch.testing.assert_close(q.sum(dim=-1),torch.ones_like(q[...,0]))


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("batch",[1,2,3])
def test_all_four_proposals_affect_foreground(arm,batch):
    dry,y,bands = mock(batch,5)
    net = adapter(arm)
    before = net(bands,dry,y)
    net.other_filter.weight.zero_()
    after = net(bands,dry,y)
    for n in range(3):
        assert not torch.equal(before[:,:,:,n],after[:,:,:,n])


@pytest.mark.parametrize("arm",m.ARMS)
def test_split_control_only_changes_projection(arm):
    dry,y,bands = mock(1,7)
    net = adapter(arm)
    old,q = net.proposals(bands,dry,y)
    a = net(bands,dry,y)
    for head in net.shares:
        head.weight.zero_()
    new,r = net.proposals(bands,dry,y)
    assert torch.equal(old,new) and not torch.equal(q,r)
    assert (r==.25).all()
    assert torch.equal(a,net(bands,dry,y))==(arm=="equal")


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("mode",range(2))
@pytest.mark.parametrize("batch",[1,2])
def test_fourth_row_matches_physical_subtraction(arm,mode,batch):
    dry,y,bands = mock(batch,8)
    net = adapter(arm)
    raw,shares = net.proposals(bands,dry,y)
    all_rows = m.allocate(raw,m.activity(dry,y),shares,equal=arm=="equal")
    assert torch.equal(net(bands,dry,y),all_rows[:,:,:,:3])
    weights = all_rows.clone()
    weights[:,:,1-mode]=0.
    actual = m.apply_filters(dry[...,128:],y[...,128:],y[...,:128],weights[:,:,:,:3],net.window)
    other = m.matrix_inputs(y[...,128:],y[...,:128])[:,:,mode]
    old = (weights[:,:-1,mode,3,:,None]*other).sum(-2)
    current = (weights[:,1:,mode,3,:,None]*other).sum(-2)
    z = (old*(1.-net.window)+current*net.window).flatten(1)
    ref = y[:,3,:,128:]+torch.stack((z,(1-2*mode)*z),dim=1)
    torch.testing.assert_close(actual[:,3],ref,atol=4.e-7,rtol=2.e-5)
    assert torch.equal(actual[:,3],dry[...,128:]-((actual[:,0]+actual[:,1])+actual[:,2]))


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("fault",["head","status","infinite"])
def test_invalid_projection_model(arm,fault):
    net = adapter(arm)
    if fault=="head":net.other_filter=torch.nn.Linear(96,24)
    if fault=="status":del net.shares[-1]
    if fault=="infinite":net.other_read.weight[0,0]=float("inf")
    with pytest.raises(ValueError):m.inspect_adapter(net,arm)
