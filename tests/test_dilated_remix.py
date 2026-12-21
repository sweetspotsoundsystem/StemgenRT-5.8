"""Synthetic filter and message routing checks. No training data or updates."""
import pytest
import torch

from stemgenrt import dilated_remix as m, dilated_remix_data as data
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
        net = m.DilatedRemix(arm)
        for output in (*net.filters,*net.output):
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
    model = m.DilatedRemix(arm)
    info = m.inspect_adapter(model,arm)
    assert info["parameters"]==167216 and info["additional_state_floats"]==13438
    assert info["added_dense_macs_per_hop"]==484480 and not info["lookahead_added_samples"]
    y,filters,memory,knots = model.initial(3)
    assert memory.shape==(3,2,254,24) and not memory.any()
    assert knots.shape==(3,1,3,2) and not knots.any()
    assert y.shape==(3,4,2,128) and filters.shape==(3,1,2,3,36)
    assert not y.any() and not filters.any()
    dry,base,x = mock()
    assert torch.equal(m.mix(model,x,dry,base,y,filters,memory,knots)[0],base)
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
    assert len(state)==17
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
@pytest.mark.parametrize("start",[4224,4352,4864,5120,6656])
@torch.no_grad()
def test_cached_training_uses_the_originals_filters_and_waveform_history(arm,start,peers,monkeypatch):
    monkeypatch.setattr(data.base,"BLOCK",512)
    dry,y,_ = mock(2,59)
    rows = data._cache(peers,dry,y,start,lambda:None)
    assert rows[4].shape==(2,2,dry.size(-1)-start+128)
    assert torch.equal(rows[4][...,128:],rows[-2])
    assert torch.equal(rows[-1],y[...,start:])
    assert rows[5].shape==(2,2,256,4)
    release = m.StreamingRemix(peers,m.DilatedRemix(arm))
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


@pytest.mark.parametrize("fault",["state","past","filters","memory","knots","arm","routing","dtype","channels","missing","partial","batch"])
def test_reject_incompatible_inputs(fault,peers):
    dry,base,x = mock()
    net = adapter("joint")
    model = m.StreamingRemix(peers,net)
    states = list(model.initial_state(3))
    with pytest.raises(ValueError):
        if fault=="state":
            model(dry,*states[:-1])
        elif fault in ("past","filters","memory","knots"):
            idx = {"past":13,"filters":14,"memory":15,"knots":16}[fault]
            states[idx]=states[idx][...,1:]
            model(dry,*states)
        elif fault=="arm":
            m.DilatedRemix("future")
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
    from stemgenrt import dilated_remix_evaluation as play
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
    start = 4224
    x,y,_ = mock(1,37)
    if fault=="short":start=4096
    if fault=="unaligned":start=4225
    if fault=="empty":start=x.size(-1)
    if fault=="input":x=x[:,:1]
    if fault=="target":y=y[:,:3]
    if fault=="dtype":x=x.double()
    with pytest.raises(ValueError):
        data._cache(peers,x,y,start,lambda:None)


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("start",[0,3,8,17])
@pytest.mark.parametrize("role",range(4))
@pytest.mark.parametrize("channel",[0,1])
def test_exact_temporal_receptive_field(arm,start,role,channel):
    """Set all weights positive to expose every address, including both extremes."""
    net = adapter(arm)
    net.input.weight.fill_(.1)
    for layer in net.blocks:
        layer.weight.fill_(.03)
    groups = torch.zeros(1,2,300,4)
    groups[0,channel,start,role]=1.
    out,_ = net.temporal(groups,net.initial(1)[2])
    active = out[0,channel].abs().sum(-1).nonzero().flatten()
    extent = 15 if arm=="compact" else 255
    assert torch.equal(active,torch.arange(start,start+extent))
    assert not out[0,1-channel].any()
    assert m.specification(arm)["normalized_groups"]==extent


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("split",[1,2,8,19,78,128,253,254,255,311])
def test_odd_causal_temporal_stack_with_arbitrary_cuts(arm,split):
    net = adapter(arm)
    a = torch.randn(2,2,349,4,generator=torch.Generator().manual_seed(52))
    _,_,mem,_ = net.initial(2)
    actual,after = net.temporal(a,mem)
    opposite,negated = net.temporal(-a,mem)
    torch.testing.assert_close(opposite,-actual)
    torch.testing.assert_close(negated,-after)
    y,state = net.temporal(a[:,:,:split],mem)
    z,final = net.temporal(a[:,:,split:],state)
    torch.testing.assert_close(actual,torch.cat((y,z),dim=2),rtol=1.e-5,atol=2.e-6)
    torch.testing.assert_close(after,final,rtol=1.e-5,atol=2.e-6)
    assert not mem.any()
    dynamic = net.temporal(a.flip(1),mem)[0]
    torch.testing.assert_close(dynamic,actual.flip(1))


@pytest.mark.parametrize("hops",[1,3,21])
@pytest.mark.parametrize("level",[0.,1.e-9,.5,10.])
def test_normalized_signed_audio_matches_manual_sums(level,hops):
    y = mock(2,hops)[1]*level
    comp = m.compress(y)
    chunks = []
    for hop in y.split(128,-1):
        power = hop.double().square().sum((1,2,3))/256
        den = torch.sqrt(power.clamp_min(1.e-12))
        for piece in hop.split(16,-1):
            chunks.append((piece.double().sum(-1)/16/den[:,None,None]).transpose(1,2))
    expected = torch.stack(chunks,dim=2).float()
    torch.testing.assert_close(comp,expected,atol=2.e-7,rtol=1.e-6)
    assert torch.isfinite(comp).all() and torch.equal(m.compress(-y),-comp)
    if level>=.5:
        assert torch.equal(comp,m.compress(y*2))


@pytest.mark.parametrize("knots",[1,5,9])
@pytest.mark.parametrize("scale",[0.,.001,1.])
def test_each_carried_point_is_bounded_and_upsampled_once(knots,scale):
    rng = torch.Generator().manual_seed(89)
    z = torch.randn(2,2,knots*8,24,generator=rng)
    weight = torch.randn(2,knots,3,24,generator=rng)
    cap = torch.rand(2,knots,3,generator=rng)*scale
    previous = torch.randn(2,1,3,2,generator=rng)
    y,last = m.synthesize(z,weight,cap,previous,m.fractions())
    frame = m.parent.frames(y)
    assert (frame.abs()<=cap[...,None,None]+2.e-7).all()
    assert torch.equal(frame[:,-1:,:,:,-1],last)
    if not scale:
        assert not y.any() and not last.any()
    t = torch.arange(1,17).div(16)
    prior = previous[:,0]
    for i in range(knots):
        limit = cap[:,i,:,None]
        left = prior.clamp(-limit,limit)
        for j in range(8):
            point = (weight[:,i,:,None]*z[:,None,:,8*i+j]).sum(-1).tanh()*limit
            expected = left[...,None]*(1.-t)+point[...,None]*t
            torch.testing.assert_close(frame[:,i,...,16*j:16*(j+1)],expected,rtol=2.e-5,atol=3.e-6)
            left = point
        prior = point


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("probe",range(3))
def test_controls_use_only_the_registered_features(arm,probe):
    net = adapter(arm)
    dry,base,x = mock(2,3)
    old = net.coefficients(x,dry,base)
    new = net.coefficients(tuple(z if i!=probe else z*0 for i,z in enumerate(x)),dry,base)
    assert torch.equal(old[2],new[2])
    assert torch.equal(old[0],net(x,dry,base))
    for i in range(3):
        assert torch.equal(old[1][:,:,i],new[1][:,:,i])==(arm=="local" and probe!=i)


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("role",range(4))
def test_zero_cap_clears_incoming_tail(arm,role):
    net = adapter(arm)
    dry,source,bands = mock(2,3)
    solo = torch.zeros_like(source)
    solo[:,role]=dry
    _,weights,cap = net.coefficients(bands,dry,solo)
    assert not cap.any()
    _,_,state,previous = net.initial(2)
    previous.add_(3.)
    z,_ = net.temporal(m.compress(solo),state)
    change,last = m.synthesize(z,weights,cap,previous,net.ramp)
    assert not change.any() and not last.any()


@pytest.mark.parametrize("error",["spacing","ramp","shape","empty","channels","dtype","memory"])
def test_temporal_contract(error):
    net = adapter("joint")
    memory = net.initial(2)[2]
    z = torch.zeros(2,2,8,4)
    with pytest.raises(ValueError):
        if error=="spacing":
            net.spacing=net.spacing[::-1]
            m.inspect_adapter(net,"joint")
        if error=="ramp":
            net.ramp[-1]=0.
            m.inspect_adapter(net,"joint")
        if error=="shape":z=z[...,:2]
        if error=="empty":z=z[:,:,:0]
        if error=="channels":z=z[:,:1]
        if error=="dtype":z=z.double()
        if error=="memory":memory=memory[:,:,:-1]
        net.temporal(z,memory)
