"""Synthetic filter and message routing checks. No training data or updates."""
import pytest
import torch

from stemgenrt import activity_remix as m, activity_remix_data as data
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
        net = m.ActivityRemix(arm)
        for output in net.filters:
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
    model = m.ActivityRemix(arm)
    info = m.inspect_adapter(model,arm)
    assert info["parameters"]==182600 and info["additional_state_floats"]==1984
    assert info["added_dense_macs_per_hop"]==315904 and not info["lookahead_added_samples"]
    y,filters,memory = model.initial(3)
    assert memory.shape==(3,31,24) and not memory.any()
    assert y.shape==(3,4,2,128) and filters.shape==(3,1,2,3,36)
    assert not y.any() and not filters.any()
    dry,base,x = mock()
    assert torch.equal(m.mix(model,x,dry,base,y,filters,memory)[0],base)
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


@pytest.mark.parametrize("mode",range(2))
@pytest.mark.parametrize("source",range(4))
@pytest.mark.parametrize("delay",m.TAPS)
def test_all_impulse_addresses(source,mode,delay):
    dry,base,_ = mock(1,5)
    past = base[...,:128]
    weights = torch.zeros(1,5,2,3,36)
    weights[:,:,mode,1,source*m.L+m.TAPS.index(delay)]=.5
    actual = m.apply_filters(dry[...,128:],base[...,128:],past,weights,m.taper())
    shifted = base[:,source,:,128-delay:640-delay]
    sign = 1-2*mode
    mono = (shifted[:,0]+sign*shifted[:,1])*.25
    expected = base[:,1,:,128:]+torch.stack((mono,sign*mono),dim=1)
    torch.testing.assert_close(actual[:,1],expected,atol=2.e-8,rtol=1.e-6)
    assert torch.equal(actual[:,(0,2)],base[:,(0,2),:,128:])
    assert torch.equal(actual[:,3],dry[...,128:]-((actual[:,0]+actual[:,1])+actual[:,2]))


@pytest.mark.parametrize("n",[1,2,5])
def test_crossfade_conditions(n):
    dry,base,_ = mock(n,4)
    coeff = torch.zeros(n,5,2,3,36)
    coeff[:,2,:,2,0]=1.
    actual = m.apply_filters(dry,base,base[...,-128:],coeff,m.taper())
    assert torch.equal(actual[..., :128],base[..., :128])
    assert torch.equal(actual[..., -128:],base[..., -128:])
    w = torch.cat((m.taper(),1.-m.taper()))
    expected = base[:,2,:,128:384]+base[:,0,:,128:384]*w
    torch.testing.assert_close(actual[:,2,:,128:384],expected,atol=2.e-8,rtol=1.e-6)
    assert w[0]==w[-1]==0 and w[127]==w[128]==1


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
    bound = m.limits().repeat(4)
    assert (signal.abs()<=bound).all()


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("batch",[1,2])
@pytest.mark.parametrize("hops",[1,3,13,39])
def test_reset_and_chunk_equivalence(arm,batch,hops,peers):
    model = m.StreamingRemix(peers,adapter(arm))
    x = mock(batch,hops)[0]
    long,state = model(x)
    assert len(state)==16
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
@pytest.mark.parametrize("start",[4096,4224,4864,5120,6656])
@torch.no_grad()
def test_cached_training_uses_the_originals_filters_and_activity(arm,start,peers,monkeypatch):
    monkeypatch.setattr(data.base,"BLOCK",512)
    dry,y,_ = mock(2,59)
    rows = data._cache(peers,dry,y,start,lambda:None)
    assert rows[4].shape==(2,2,dry.size(-1)-start+128)
    assert torch.equal(rows[4][...,128:],rows[-2])
    assert torch.equal(rows[-1],y[...,start:])
    assert rows[5].shape==(2,31,24)
    release = m.StreamingRemix(peers,m.ActivityRemix(arm))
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


@pytest.mark.parametrize("fault",["state","past","filters","memory","arm","routing","dtype","channels","missing","partial","batch"])
def test_reject_incompatible_inputs(fault,peers):
    dry,base,x = mock()
    net = adapter("joint")
    model = m.StreamingRemix(peers,net)
    states = list(model.initial_state(3))
    with pytest.raises(ValueError):
        if fault=="state":
            model(dry,*states[:-1])
        elif fault in ("past","filters","memory"):
            idx = {"past":13,"filters":14,"memory":15}[fault]
            states[idx]=states[idx][...,1:]
            model(dry,*states)
        elif fault=="arm":
            m.ActivityRemix("future")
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
    from stemgenrt import activity_remix_evaluation as play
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


@pytest.mark.parametrize("frame",[0,1,16,127,128,255,383])
def test_physical_signals_are_past_only(frame):
    # The last sample of the emitted hop is available for filter prediction.
    # With fixed coefficients an impulse cannot move back even one sample.
    x = torch.zeros(1,4,2,384)
    x[:,2,:,frame]=1.
    z = m.matrix_inputs(x,torch.zeros(1,4,2,128))
    for j,lag in enumerate(m.TAPS):
        probe = z[0,:,0,2*m.L+j].flatten()
        if frame+lag>=384:
            assert not probe.any()
        else:
            assert torch.equal(probe.nonzero().flatten(),torch.tensor([frame+lag]))
    assert not z[:,:,1].any()


@pytest.mark.parametrize("fault",["short","unaligned","empty","input","target","dtype"])
def test_forbid_incomplete_feature_history(fault,peers):
    start = 4096
    x,y,_ = mock(1,37)
    if fault=="short":start=3968
    if fault=="unaligned":start=4097
    if fault=="empty":start=x.size(-1)
    if fault=="input":x=x[:,:1]
    if fault=="target":y=y[:,:3]
    if fault=="dtype":x=x.double()
    with pytest.raises(ValueError):
        data._cache(peers,x,y,start,lambda:None)

@pytest.mark.parametrize("scale",m.SCALES)
@pytest.mark.parametrize("t",[0,1,2,3,7,8,13,15,16,17,30,31,32,41,63])
def test_details_against_average_of_explicit_halves(scale,t):
    s = torch.randn(2,95,24,generator=torch.Generator().manual_seed(71))
    values,last = m.details(s[:,31:],s[:,:31])
    assert torch.equal(last,s[:,-31:])
    k = m.SCALES.index(scale)+1
    group = s[:,32+t-scale:32+t]
    left,right = group.chunk(2,dim=1)
    expected = right.mean(1)-left.mean(1)
    torch.testing.assert_close(values[:,t,24*k:24*(k+1)],expected,rtol=3.e-6,atol=2.e-7)


@pytest.mark.parametrize("k",list(range(33)))
def test_exact_impulse_phases(k):
    x = torch.zeros(1,33,24)
    x[0,32-k,6]=1.
    info,history = m.details(x[:,31:],x[:,:31])
    expected = [float(k==0)]+[(2. if k<n//2 else -2.)/n if k<n else 0. for n in m.SCALES]
    assert torch.equal(info[0,-1,6::24],torch.tensor(expected))
    assert torch.equal(history,x[:,-31:])
    reduced,_ = m.details(x[:,31:],x[:,:31],instant=True)
    assert torch.equal(reduced[:,:,:24],info[:,:,:24]) and not reduced[:,:,24:].any()


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("size",[1,2,7,16,31,32,37,130])
def test_control_and_memory(arm,size):
    dry,src,x = mock(1,67)
    model = adapter(arm)
    old = torch.rand(1,31,24,generator=torch.Generator().manual_seed(37))
    all_weights,end = model.advance(x,dry,src,old)
    changed,other = model.advance(x,dry,src,old*0.)
    assert torch.equal(all_weights[:,:31],changed[:,:31])==(arm=="instant")
    assert torch.equal(all_weights[:,31:],changed[:,31:]) and torch.equal(end,other)
    current = old
    blocks=[]
    for left in range(0,67,size):
        high = left+size
        y,current = model.advance([u[:,left:high] for u in x],dry[...,128*left:128*high],
                                  src[...,128*left:128*high],current)
        blocks.append(y)
    torch.testing.assert_close(torch.cat(blocks,1),all_weights,atol=2.e-6,rtol=2.e-5)
    assert torch.equal(end,current)


@pytest.mark.parametrize("n",[1,31,32,65,256])
def test_constant_and_independent_channels(n):
    row = torch.arange(24).float().reshape(1,1,24)
    z,end = m.details(row.expand(1,n,-1),row.expand(1,31,-1))
    assert not z[...,24:].any() and torch.equal(end,row.expand(1,31,-1))
    # Never use the opposite endpoint as a left pad during startup.
    a = torch.zeros(1,n,24)
    b = a.clone()
    b[:,-1]=row[0]
    u = m.details(a,end)[0]
    v = m.details(b,end)[0]
    assert torch.equal(u[:,:-1],v[:,:-1])
    assert not torch.equal(u[:,-1],v[:,-1])


@pytest.mark.parametrize("error",["batch","width","length","dtype","grad","rank","empty"])
def test_history_rejections(error):
    old = torch.zeros(3,31,24)
    signal = torch.zeros(3,8,24)
    if error=="batch":old=old[:1]
    if error=="width":old=old[...,:23]
    if error=="length":old=old[:,:30]
    if error=="dtype":old=old.double()
    if error=="grad":old=old.requires_grad_()
    if error=="rank":signal=signal[...,None]
    if error=="empty":signal=signal[:,:0]
    with pytest.raises(ValueError):
        m.details(signal,old)
