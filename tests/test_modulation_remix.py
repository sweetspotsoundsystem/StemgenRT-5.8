"""Synthetic filter and message routing checks. No training data or updates."""
import pytest
import torch

from stemgenrt import modulation_remix as m, modulation_remix_data as data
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
        net = m.ModulationRemix(arm)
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
    model = m.ModulationRemix(arm)
    info = m.inspect_adapter(model,arm)
    assert info["parameters"]==172448 and info["additional_state_floats"]==2480
    assert info["added_dense_macs_per_hop"]==360832 and not info["lookahead_added_samples"]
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


@pytest.mark.parametrize("mode",range(2))
@pytest.mark.parametrize("source",range(8))
@pytest.mark.parametrize("delay",m.TAPS)
def test_all_impulse_addresses(source,mode,delay):
    dry,base,_ = mock(1,5)
    base = m.modulate(dry,base,m.edge_window())
    past = base[...,:128]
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
    base = m.modulate(dry,base,m.edge_window())
    coeff = torch.zeros(n,5,2,3,72)
    coeff[:,2,:,2,0]=1.
    actual = m.apply_filters(dry,base,base[...,-128:],coeff,m.taper())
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
    release = m.StreamingRemix(peers,m.ModulationRemix(arm))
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
            m.ModulationRemix("future")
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
    from stemgenrt import modulation_remix_evaluation as play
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
def test_physical_signals_are_past_only(frame):
    # The last sample of the emitted hop is available for filter prediction.
    # With fixed coefficients an impulse cannot move back even one sample.
    x = torch.zeros(1,8,2,384)
    x[:,2,:,frame]=1.
    z = m.matrix_inputs(x,torch.zeros(1,8,2,128))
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


@pytest.mark.parametrize("reflected",[False,True])
@pytest.mark.parametrize("at",[0,1,4,15,16,44,63,64,101,111,112,126,127])
@pytest.mark.parametrize("role",range(4))
def test_analytic_impulse_and_truncated_power_average(at,role,reflected):
    """An asymmetric stereo pulse controls a constant mid and side source."""
    y = torch.zeros(1,4,2,128)
    y[0,role,0]=.125
    y[0,role,1]=-.0625
    y[0,(role+1)%4,:,at]=torch.tensor([.5,1.])
    dry = y.sum(1)
    extra = m.modulate(dry,y,m.edge_window(),reflected)[:,role+4]
    env = torch.tensor([.625/(min(127,i+4)-max(0,i-4)+1) if abs(i-at)<=4 else 0.
                        for i in range(128)],dtype=torch.float64)
    level = (env-env.mean())/(env+env.mean())
    if reflected:
        level = level.flip(-1)
    pos = torch.arange(128,dtype=torch.float64)
    taper = torch.sin(torch.minimum(pos,127-pos).clamp_max(16.)*torch.pi/32.)**2
    centered = level-(level*taper).sum()/taper.sum()
    target = (y[:,role]*taper*centered*.5).float()
    torch.testing.assert_close(extra,target,atol=3.e-8,rtol=2.e-6)
    assert extra.any() and not extra[...,0].any() and not extra[...,-1].any()
    assert torch.equal(extra[:,0],-2*extra[:,1])


@pytest.mark.parametrize("reflected",[False,True])
@pytest.mark.parametrize("hops",[1,2,11])
@pytest.mark.parametrize("level",[0.,1.e-22,1.e-9,1.e-6,.01,1.,8.])
def test_offset_bounded_orthogonal_and_polarity_odd(reflected,hops,level):
    x,y,_ = mock(3,hops)
    x,y = x*level,y*level
    edge = m.edge_window()
    assert torch.equal(edge,edge.flip(-1))
    raw = m.modulate(x,y,edge,reflected)
    assert torch.equal(raw[:,:4],y)
    assert torch.equal(raw,-m.modulate(-x,-y,edge,reflected))
    q = m.frames(raw[:,4:])
    z = m.frames(y)
    assert torch.isfinite(q).all() and (q.abs()<=z.abs()).all()
    assert not q[...,0].any() and not q[...,-1].any()
    correction = (q.double()*z.double()).sum((-1,-2)).abs()
    assert (correction<=z.double().square().sum((-1,-2))*2.e-7).all()
    assert torch.isfinite(m.signals(x,y)[0]).all()
    assert torch.isfinite(m.signals(x,y)[1]).all()
    if level<=1.e-9:
        assert not q.any()
    elif level>=.01:
        assert q.any()
        assert torch.equal(2*raw,m.modulate(2*x,2*y,edge,reflected))
        assert torch.equal(raw.flip(2),m.modulate(x.flip(1),y.flip(2),edge,reflected))


@pytest.mark.parametrize("role",range(4))
@pytest.mark.parametrize("reflected",[False,True])
def test_only_the_complement_triggers_a_source(role,reflected):
    x,y,_ = mock()
    carrier = y[:,role]
    f = lambda dry: m.modulate(dry,y,m.edge_window(),reflected)[:,4+role]
    assert not f(carrier).any()
    # A constant or alternating signal has exactly constant stereo power.
    values = (torch.arange(128)%2)*2.-1.
    exact = (carrier*128).round()/128
    y[:,role] = exact
    for tone in (torch.ones_like(values),values):
        assert not f(exact+.25*tone.repeat(4)).any()
    assert f(x).any()


@pytest.mark.parametrize("hops",[1,2,4,13])
def test_timing_control_uses_the_same_features_and_weights(hops):
    dry,base,x = mock(2,hops)
    joint,control = map(adapter,("joint","reflected"))
    assert torch.equal(joint(x,dry,base),control(x,dry,base))
    aligned = joint.carriers(dry,base)
    reflected = control.carriers(dry,base)
    assert torch.equal(aligned[:,:4],reflected[:,:4])
    assert not torch.equal(aligned[:,4:],reflected[:,4:])
    z = joint.initial(2)
    a,b = [m.mix(net,x,dry,base,*z) for net in (joint,control)]
    assert not torch.equal(a[0],b[0])
    assert torch.equal(a[1],aligned[...,-128:]) and torch.equal(b[1],reflected[...,-128:])
    assert torch.equal(a[2],b[2])
    assert m.specification("joint")|dict(arm="reflected",reflect_envelope=True)==m.specification("reflected")


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("later",[1,2,3,4,10])
def test_no_change_before_modified_hop(arm,later):
    net = adapter(arm)
    dry,base,bands = mock(2,later+1)
    prior = net.initial(2)
    before = m.mix(net,bands,dry,base,*prior)
    base[...,-128:] = base[...,-128:].roll(11,dims=-1)
    after = m.mix(net,bands,dry,base,*prior)
    assert torch.equal(before[0][...,:later*128],after[0][...,:later*128])
    assert not torch.equal(before[0][...,later*128:],after[0][...,later*128:])


@pytest.mark.parametrize("arm",m.ARMS)
def test_reject_changed_taper_or_wrong_input_bank(arm):
    net = adapter(arm)
    dry,base,bands = mock()
    with pytest.raises(ValueError):
        net(bands,dry,net.carriers(dry,base))
    net.edge[0]=1.
    with pytest.raises(ValueError):
        m.inspect_adapter(net,arm)
