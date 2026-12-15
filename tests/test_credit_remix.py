"""Synthetic filter and message routing checks. No training data or updates."""
import pytest
import torch

from stemgenrt import credit_remix as m, credit_remix_data as data
from stemgenrt import specialist_exchange_stream as stream, credit_limits as guard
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
        net = m.CreditRemix(arm)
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
    model = m.CreditRemix(arm)
    info = m.inspect_adapter(model,arm)
    assert info["parameters"]==172448 and info["additional_state_floats"]==2576
    assert info["added_dense_macs_per_hop"]==375168
    assert info["history_hops"]==16 and not info["lookahead_added_samples"]
    assert info["shared_fraction"]==(.5 if arm!="instant" else 0.)
    assert info["centres"]==["zero","dry"]
    y,filters,savings = model.initial(3)
    assert savings.shape==(3,16,3,2) and not savings.any()
    assert y.shape==(3,8,2,128) and filters.shape==(3,1,2,3,72)
    assert not y.any() and not filters.any()
    dry,base,x = mock()
    assert torch.equal(m.mix(model,x,dry,base,y,filters,savings)[0],base[:,:4])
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
@pytest.mark.parametrize("hops",[1,3,13,20])
def test_reset_and_chunk_equivalence(arm,batch,hops,peers):
    model = m.StreamingRemix(peers,adapter(arm))
    x = mock(batch,hops)[0]
    long,state = model(x)
    assert len(state)==16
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
@pytest.mark.parametrize("start",[2176,2432,2560,2816,4224])
@torch.no_grad()
def test_cached_training_uses_the_correct_three_histories(arm,start,peers,monkeypatch):
    monkeypatch.setattr(data.base,"BLOCK",512)
    dry,y,_ = mock(2,41)
    rows = data._cache(peers,dry,y[:,:4],start,lambda:None)
    assert rows[4].shape==(2,2,dry.size(-1)-start+2176)
    assert torch.equal(rows[4][...,2176:],rows[-2])
    assert torch.equal(rows[-1],y[:,:4,:,start:])
    release = m.StreamingRemix(peers,m.CreditRemix(arm))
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


@pytest.mark.parametrize("fault",["state","past","filters","history","arm","routing","dtype","channels","missing","partial","batch"])
def test_reject_incompatible_inputs(fault,peers):
    dry,base,x = mock()
    net = adapter("joint")
    model = m.StreamingRemix(peers,net)
    states = list(model.initial_state(3))
    with pytest.raises(ValueError):
        if fault=="state":
            model(dry,*states[:-1])
        elif fault in ("past","filters","history"):
            idx = {"past":13,"filters":14,"history":15}[fault]
            states[idx]=states[idx][...,1:]
            model(dry,*states)
        elif fault=="arm":
            m.CreditRemix("future")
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
    from stemgenrt import credit_remix_evaluation as play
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


def silence(n):
    return torch.zeros(n,m.HISTORY,3,2)


def guard_call(dry,old,y,carry=True,state=None):
    return guard.protect(dry,old,y,m.edge_weights(),silence(dry.size(0)) if state is None else state,carry)


@pytest.mark.parametrize("carry",[True,False])
@pytest.mark.parametrize("scale",[1.e-10,1.e-6,1.e-3,.1,1.,12.])
@pytest.mark.parametrize("strength",[-12.,-1.,0.,.7,4.])
@pytest.mark.parametrize("silent",[True,False])
def test_both_energy_limits_on_every_prefix(carry,scale,strength,silent):
    dry,base,_ = mock(2,39)
    dry = dry*(0. if silent else scale)
    old = base[:,:3]*scale
    proposed = old+(base[:,5:]-base[:,:3])*(strength*scale)
    actual,q = guard_call(dry,old,proposed,carry)
    assert torch.isfinite(actual).all() and torch.isfinite(q).all() and q.min()>=0.
    if not strength:
        assert torch.equal(actual,old) and not q.any()
    if silent:
        assert not q.any()
    for center in (0.,dry[:,None].double()):
        def error(signal):
            return m.frames(signal.double()-center).square().sum((-1,-2))
        before,after = error(old),error(actual)
        assert (after.cumsum(1)<=1.005*before.cumsum(1)+1.e-30).all()
        if not carry:
            assert (after<=1.005*before+1.e-30).all()
    assert torch.equal(actual[...,::128],old[...,::128])
    assert torch.equal(actual[...,127::128],old[...,127::128])


@pytest.mark.parametrize("a,b,expected",[
    (2.,0.,(.5,0.)),(-2.,0.,(1.-.65**.5,0.)),(.3,.1,(.3,.1)),
    (.3,-1.6,(.3,-.4)),(.3,2.,(.3,.4)),(.3,.4,(.3,.4))])
def test_circle_and_single_sphere_solutions(a,b,expected):
    def v(x,y):
        return torch.tensor([[[[[x,y]]]]],dtype=torch.float64)
    got = guard.intersection(v(1.,0.),v(.3,.4),v(a,b),torch.ones(2))
    torch.testing.assert_close(got,v(*expected),rtol=1.e-12,atol=1.e-12)


@pytest.mark.parametrize("role",range(3))
@pytest.mark.parametrize("bound",[0.,1.])
@pytest.mark.parametrize("scale",[0.,1.e-10,1.e-3,1.])
def test_exact_endpoint_and_finite_signal_derivative(role,bound,scale):
    dry,y,_ = mock(2,19)
    dry = dry*scale
    old = y[:,:3]*scale
    old[:,role]=dry*bound
    test = y[:,5:].clone().requires_grad_()
    signal,q = guard_call(dry,old,test)
    assert torch.equal(old[:,role],signal[:,role])
    assert torch.isfinite(q).all()
    signal.square().mean().backward()
    assert torch.isfinite(test.grad).all()


@pytest.mark.parametrize("hop",[0,1,8,16,17,36])
@pytest.mark.parametrize("carry",[True,False])
def test_earn_first_and_expire_exactly(hop,carry):
    dry = torch.zeros(1,2,37*128)
    dry[:,:,27::128] = 1.
    old = .3*dry[:,None].repeat(1,3,1,1)
    old[:,:,:,60::128] = .5
    proposal = old.clone()
    if hop:
        proposal[:,0,:,60] = 0.
    offset = 60+hop*128
    proposal[:,0,:,offset] = .7
    y,q = guard_call(dry,old,proposal,carry)
    fraction = (.5*.25/16)/(.7**2-.5**2) if 0<hop<=16 and carry else 0.
    torch.testing.assert_close(y[0,0,0,offset],torch.tensor(.5+.2*fraction),rtol=1.e-5,atol=1.e-6)
    assert torch.equal(old[:,1:],y[:,1:])
    assert not q[:,:,1:].any()


@pytest.mark.parametrize("block",[1,2,5,16,17,39])
@pytest.mark.parametrize("carry",[True,False])
def test_independent_decks_and_arbitrary_blocking(block,carry):
    dry,y,_ = mock(3,39)
    old = y[:,:3]
    proposal = old+.3*(y[:,4:7]-old)
    full,end = guard_call(dry,old,proposal,carry)
    inv,last = guard_call(-dry,-old,-proposal,carry)
    assert torch.equal(full,-inv) and torch.equal(end,last)
    for i in range(3):
        history = silence(1)
        blocks = []
        for k in range(0,39,block):
            def part(value):
                return value[i:i+1,...,k*128:(k+block)*128]
            v,history = guard_call(part(dry),part(old),part(proposal),carry,history)
            blocks.append(v)
        assert torch.equal(torch.cat(blocks,dim=-1),full[i:i+1])
        assert torch.equal(history,end[i:i+1])


@pytest.mark.parametrize("when",[0,4,5,15,16,29,51])
@pytest.mark.parametrize("carry",[True,False])
def test_conservation_no_future_or_reuse(when,carry):
    amounts = torch.zeros(1,70,3,2)
    amounts[0,when,2,1]=8.
    usable,_ = guard.distribute(amounts,silence(1),carry)
    expected = amounts.clone()
    if carry:
        expected[0,when,2,1]=4.
        expected[0,when+1:when+17,2,1]=.25
    assert torch.equal(usable,expected) and usable.sum()==8.
    assert (usable.cumsum(1)<=amounts.cumsum(1)).all()


@pytest.mark.parametrize("fault",["window","proposal","old","length","type","empty","state","flag","device"])
def test_require_aligned_inputs(fault):
    dry,y,_ = mock(2)
    old = y[:,:3]
    props = old.clone()
    window = m.edge_weights()
    history = silence(2)
    carry = True
    if fault=="window":window=window[:-1]
    elif fault=="proposal":props=props[:,1:]
    elif fault=="old":old=old[:,1:]
    elif fault=="length":old=props=old[...,:105]
    elif fault=="type":history=history.double()
    elif fault=="empty":old=props=old[:0]
    elif fault=="state":history=history[:,:1]
    elif fault=="flag":carry=1
    elif fault=="device":dry=dry.to("meta")
    with pytest.raises(ValueError):
        guard.protect(dry,old,props,window,history,carry)


@pytest.mark.parametrize("start",[0,128,2048,2175,2177,4096])
def test_require_complete_credit_history(peers,start):
    x,y,_ = mock(2,32)
    with pytest.raises(ValueError):
        data._cache(peers,x,y[:,:4],start,lambda:None)


@pytest.mark.parametrize("field",["edge","weights","nonfinite","window"])
def test_reject_altered_bank(field):
    model = adapter("joint")
    if field=="weights":model.filters[1]=torch.nn.Linear(96,15)
    if field=="edge":model.edges[:2].fill_(.1)
    if field=="nonfinite":model.filters[2].bias[4]=float("nan")
    if field=="window":model.window.fill_(0.)
    with pytest.raises(ValueError):
        m.inspect_adapter(model,"joint")
