"""Synthetic filter and message routing checks. No training data or updates."""
import pytest
import torch

from stemgenrt import preview_remix as m, preview_remix_data as data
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
        net = m.PreviewRemix(arm)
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
    model = m.PreviewRemix(arm)
    info = m.inspect_adapter(model,arm)
    assert info["parameters"]==172448 and info["additional_state_floats"]==1456
    assert info["added_dense_macs_per_hop"]==360832 and not info["lookahead_added_samples"]
    y,filters = model.initial(3)
    assert y.shape==(3,4,2,128) and filters.shape==(3,1,2,3,72)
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


@pytest.mark.parametrize("mode",range(2))
@pytest.mark.parametrize("source",range(4))
@pytest.mark.parametrize("delay",m.TAPS)
def test_all_impulse_addresses(source,mode,delay):
    dry,base,_ = mock(1,5)
    past = base[:,:4,:,:128]
    weights = torch.zeros(1,5,2,3,72)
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
    coeff = torch.zeros(n,5,2,3,72)
    coeff[:,2,:,2,0]=1.
    actual = m.apply_filters(dry,base,base[:,:4,:,-128:],coeff,m.taper())
    assert torch.equal(actual[..., :128],base[:,:4,:, :128])
    assert torch.equal(actual[..., -128:],base[:,:4,:, -128:])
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
    part = rows[3][:,4:]
    actual = torch.nn.functional.pad(dry[...,start:],(0,128))
    assert torch.equal(part[:,3],actual-((part[:,0]+part[:,1])+part[:,2]))
    release = m.StreamingRemix(peers,m.PreviewRemix(arm))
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
            m.PreviewRemix("future")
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
    from stemgenrt import preview_remix_evaluation as play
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


@pytest.mark.parametrize("frame",[0,1,16,127,128,255,383])
def test_original_taps_are_past_only(frame):
    # The last sample of the emitted hop is available for filter prediction.
    # The original 36 inputs retain the same trailing offsets.
    x = torch.zeros(1,8,2,384)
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
    start = 128
    x,y,_ = mock(1,4)
    y = y[:,:4]
    if fault=="short":start=0
    if fault=="unaligned":start=129
    if fault=="empty":start=x.size(-1)
    if fault=="input":x=x[:,:1]
    if fault=="target":y=y[:,:3]
    if fault=="dtype":x=x.double()
    with pytest.raises(ValueError):
        data._cache(peers,x,y,start,lambda:None)


@pytest.mark.parametrize("mode",range(2))
@pytest.mark.parametrize("source",range(4))
@pytest.mark.parametrize("j",range(9))
@pytest.mark.parametrize("trailing",[False,True])
def test_every_extra_tap(source,mode,j,trailing):
    dry,bank,_ = mock(2,4)
    past = bank[:,:4,:,:128]
    active = bank[...,128:].clone()
    # Give each hop distinct provisional content. Force one hop to be limited.
    active[:,4:,:,128:256] *= 100.
    entries = m.matrix_inputs(active,past,trailing)
    assert entries.shape==(2,3,2,72,128)
    index = (source+4)*m.L+j
    coeff = torch.zeros(2,4,2,3,72)
    coeff[:,:,mode,1,index]=.5
    y=m.apply_filters(dry[...,128:],active,past,coeff,m.taper(),trailing)
    sign = 1-2*mode
    for t in range(3):
        block = active[...,128*t:128*(t+1)]
        now,tail = block[:,:4],block[:,4:]
        ratio = (now.square().sum((1,2,3))/tail.square().sum((1,2,3))).sqrt().clamp_max(1.)
        if t==1:assert bool((ratio<1.).all())
        if trailing:
            left = 128*(t+1)-m.BACK[j]
            signal = bank[:,source,:,left:left+128]
        else:
            lead = m.AHEAD[j]
            signal = torch.cat((now[:,source,:,lead:],tail[:,source,:,:lead]*ratio[:,None,None]),-1)
        probe = .5*(signal[:,0]+sign*signal[:,1])
        torch.testing.assert_close(entries[:,t,mode,index],probe,rtol=1.e-6,atol=3.e-8)
        expect = now[:,1]+.5*torch.stack((probe,sign*probe),dim=1)
        torch.testing.assert_close(y[:,1,:,128*t:128*(t+1)],expect,rtol=2.e-6,atol=3.e-8)
    assert torch.equal(y[:,(0,2)],active[:,(0,2)])
    assert torch.equal(y[:,3],dry[...,128:]-((y[:,0]+y[:,1])+y[:,2]))


@pytest.mark.parametrize("gain",[0.,1.e-12,.01,1.,4.,1000000.])
@pytest.mark.parametrize("silent",[True,False])
def test_preview_energy_and_zero(gain,silent):
    _,bank,_ = mock()
    current = m.frames(bank[:,:4])
    if silent:current *= 0.
    preview = m.frames(bank[:,4:])*gain
    out = m.cap_preview(current,preview)
    def power(t):return t.double().square().sum((2,3,4))
    assert torch.isfinite(out).all()
    assert (power(out)<=power(current)*1.000001).all()
    assert (power(out)<=power(preview)*1.000001).all()
    if not silent and gain<=1.:assert torch.equal(out,preview)
    if silent or not gain:assert not out.any()


@pytest.mark.parametrize("source",m.SOURCES)
@pytest.mark.parametrize("hops",[1,2,5,16])
def test_partial_frames_are_exact(source,hops,peers):
    child = peers[source]
    rng = torch.Generator().manual_seed(853)
    raw = torch.randn(3,1,2,hops,256,generator=rng)
    previous = torch.randn(3,1,2,128,generator=rng)
    y,next_part,last = m.sample_halves(child,raw,previous)
    for j in range(hops):
        values = raw[:,:,:,j]*child.synthesis.spectral_window
        denominator = child.synthesis.spectral_denominator
        expected = (values[...,:128]+previous)/denominator
        previous = values[...,128:]
        assert torch.equal(y[...,128*j:128*(j+1)],expected[:,0])
        assert torch.equal(next_part[...,128*j:128*(j+1)],(previous/denominator)[:,0])
    assert torch.equal(last,previous)
    if hops==1:
        ref = m.sample_halves(child,raw,torch.zeros_like(previous),export=True)
        assert torch.equal(next_part,ref[1]) and torch.equal(last,ref[2])


@pytest.mark.parametrize("hops",[1,3,9])
def test_provisional_signals_are_aligned_to_incoming_audio(hops,peers):
    x,_,_ = mock(2,hops)
    state = stream.begin(peers,2)
    _,dry,bank,after = m.original(peers,x,state)
    expected,ref = stream.render(peers,None,x,state)
    assert torch.equal(bank[:,:4],expected)
    for a,b in zip(after,ref,strict=True):assert torch.equal(a,b)
    assert torch.equal(dry[...,128:],x[...,:-128])
    assert torch.equal(bank[:,7],x-((bank[:,4]+bank[:,5])+bank[:,6]))
    for j,(role,i) in enumerate(zip(m.SOURCES,(3,8,12),strict=True)):
        pending = after[i][:,0]/peers[role].synthesis.spectral_denominator
        assert torch.equal(bank[:,4+j,:,-128:],pending)


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("cut",[1,2,4,7])
def test_later_calls_cannot_influence_a_finished_hop(arm,cut,peers):
    x,_,_ = mock(1,8)
    later = x.clone()
    later[...,cut*128:] *= -9.
    net = m.StreamingRemix(peers,adapter(arm))
    first = net(x)[0]
    changed = net(later)[0]
    assert torch.equal(first[...,:128*cut],changed[...,:128*cut])
    assert not torch.equal(first[...,128*cut:],changed[...,128*cut:])


def test_temporal_control_matches_learned_paths():
    dry,bank,bands = mock()
    joint = adapter("joint")
    control = adapter("trailing")
    assert torch.equal(control(bands,dry,bank),joint(bands,dry,bank))
    assert m.specification("joint")["extra_sample_offsets"]==list(m.AHEAD)
    assert m.specification("trailing")["extra_sample_offsets"]==[-k for k in m.BACK]
    assert set(m.BACK).isdisjoint(m.TAPS)
    assert len(set(m.BACK))==len(set(m.AHEAD))==m.L
    assert all(0<k<=m.H//2 for k in m.AHEAD)
    assert all(0<k<=m.H for k in m.BACK)
    assert not torch.equal(m.mix(joint,bands,dry,bank,*joint.initial(3))[0],
                           m.mix(control,bands,dry,bank,*control.initial(3))[0])
