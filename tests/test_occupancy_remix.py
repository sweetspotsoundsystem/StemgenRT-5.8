"""Synthetic filter and message routing checks. No training data or updates."""
import pytest
import torch

from stemgenrt import occupancy_remix as m, occupancy_remix_data as data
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
        net = m.OccupancyRemix(arm)
        for output in (*net.filters,*net.heads):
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
    model = m.OccupancyRemix(arm)
    info = m.inspect_adapter(model,arm)
    assert info["parameters"]==173321 and info["additional_state_floats"]==2480
    assert info["added_dense_macs_per_hop"]==366304
    assert info["extra_inner_products"]==18 and not info["lookahead_added_samples"]
    assert info["condition_labels"]==(arm!="latent") and info["conditions"]==list(m.LEVELS)
    assert len(list(model.parameters()))==30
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
    release = m.StreamingRemix(peers,m.OccupancyRemix(arm))
    original = release.separate(dry,512)[...,start:]
    assert torch.equal(original,data.predict(peers,rows))
    chosen = adapter(arm)
    direct = m.StreamingRemix(peers,chosen).separate(dry,512)[...,start:]
    trial = data.predict(peers,rows,chosen)
    cached = trial.waveform
    assert trial.messages.shape==(2,cached.size(-1)//128,3,3)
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
            m.OccupancyRemix("future")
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
    from stemgenrt import occupancy_remix_evaluation as play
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


@pytest.mark.parametrize("length",[1,3,19])
@pytest.mark.parametrize("scale",[0.,1.e-7,.03,1.,12.])
@pytest.mark.parametrize("condition",[0,2])
@pytest.mark.parametrize("factor",[-6.,-.2,0.,.1,.9,1.,2.])
def test_endpoint_radius_and_edges(length,scale,condition,factor):
    dry,base,_ = mock(2,length)
    dry,old = dry*scale,base[:,:3]*scale
    ref = torch.zeros_like(old) if condition==0 else dry[:,None].expand_as(old)
    altered = ref+factor*(old-ref)
    votes = torch.zeros(2,length,3,3)
    votes[...,condition] = 1.
    actual = m.interpolate(dry,old,altered,votes,m.bound.edge_weights())
    def energy(x):
        return m.frames(x-ref).double().square().sum((-1,-2))
    assert (energy(actual)<=energy(old)*(1.+4.e-6)+1.e-16).all()
    assert torch.equal(actual[...,::128],old[...,::128])
    assert torch.equal(actual[...,127::128],old[...,127::128])
    assert torch.isfinite(actual).all()


@pytest.mark.parametrize("gain",[0.,.1,.33,.5,.67,.9,1.])
@pytest.mark.parametrize("p",[0.,.31,.5,.65,.9,1.])
def test_closed_form_for_flat_stereo(gain,p):
    dry = torch.ones(2,2,256)
    old = dry[:,None].repeat(1,3,1,1)*gain
    other = 1.-gain
    weights = m.bound.edge_weights()
    total = gain**2+other**2
    for label,level,centre in [(0,other,0.),(2,gain,1.)]:
        votes = torch.zeros(2,2,3,3)
        votes[...,label] = p
        votes[...,1] = 1.-p
        actual = m.interpolate(dry,old,old,votes,weights)
        probability = p*min(1.,2.*level**2/total)
        strength = .5*max(0.,2.*probability-1.)**2
        target = old+p*strength*weights.repeat(2)*(centre-old)
        torch.testing.assert_close(actual,target,rtol=1.e-6,atol=2.e-7)
        if gain in (0.,1.) or p<=.5:
            assert torch.equal(actual,old)


@pytest.mark.parametrize("size",[1,2,5])
@pytest.mark.parametrize("hops",[1,3,9])
def test_interpolated_output_matches_three_separate_branches(size,hops):
    dry,base,_ = mock(size,hops)
    old = base[:,:3]
    proposed = old.flip(-1)*1.5
    p = torch.randn(size,hops,3,3).softmax(-1)
    w = m.bound.edge_weights()
    actual = m.interpolate(dry,old,proposed,p,w)
    dry64 = dry.double()[:,None]
    x,y = old.double(),proposed.double()
    def hopsum(t):
        return (t.unflatten(-1,(-1,128)).square()*w).sum((2,4))
    left = hopsum(x)
    right = hopsum(x-dry64)
    total = left+right
    expected = torch.zeros_like(x)
    def spread(t):
        return t[:, :,None].repeat_interleave(128,dim=-1)
    for i,anchor,opposite in [(0,0.,right),(1,0.,None),(2,dry64,left)]:
        alpha = p[:,:,:,i].transpose(1,2).double()
        proposal = y
        if opposite is not None:
            scale = (hopsum(x-anchor)/hopsum(y-anchor)).sqrt().clamp_max(1.)
            q = alpha*(2.*opposite/total).clamp_max(1.)
            scale = scale*(1.-.5*(2.*q-1.).clamp_min(0.).square())
            proposal = anchor+spread(scale)*(proposal-anchor)
        expected+=spread(alpha)*(proposal-x)
    torch.testing.assert_close(actual.double(),x+expected*w.repeat(hops),rtol=2.e-6,atol=3.e-7)
    reversed_ears = m.interpolate(dry.flip(1),old.flip(2),proposed.flip(2),p,w)
    torch.testing.assert_close(actual.flip(2),reversed_ears,rtol=3.e-6,atol=3.e-7)


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("source",range(3))
def test_classification_uses_the_declared_route(arm,source):
    net = adapter(arm)
    dry,base,bands = mock()
    alternate = tuple(x if i!=source else x*0. for i,x in enumerate(bands))
    original = net.estimate(bands,dry,base)[1]
    altered = net.estimate(alternate,dry,base)[1]
    assert original.shape==(3,4,3,3)
    for i in range(3):
        assert torch.equal(original[:,:,i],altered[:,:,i])==(arm=="local" and i!=source)
    assert torch.equal(original,net.estimate(bands,-dry,-base)[1])
    assert torch.equal(net.estimate(bands,dry,base)[0],net(bands,dry,base))


@pytest.mark.parametrize("defect",["dry","proposed","old","probability","dtype","time","taper","zero"])
def test_reject_bad_interpolation(defect):
    dry,base,_ = mock()
    old = base[:,:3]
    proposal = old.clone()
    votes = torch.zeros(3,4,3,3)
    w = m.bound.edge_weights()
    if defect=="dry":dry=dry[:,:1]
    if defect=="proposed":proposal=base
    if defect=="old":old=old[:,:2]
    if defect=="probability":votes=votes[...,1:]
    if defect=="dtype":votes=votes.double()
    if defect=="time":votes=votes[:,1:]
    if defect=="taper":w=w[:120]
    if defect=="zero":old=proposal=old[:0]
    with pytest.raises(ValueError):
        m.interpolate(dry,old,proposal,votes,w)


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("which",["scale","window","edge","logits","width","length"])
def test_reject_corrupt_adapter(arm,which):
    net = adapter(arm)
    if which=="logits":net.heads[0].bias.zero_().add_(float("nan"))
    elif which=="width":net.heads[1] = torch.nn.Linear(4,3)
    elif which=="length":del net.heads[2]
    else:getattr(net,which).fill_(float("inf"))
    with pytest.raises(ValueError):
        m.inspect_adapter(net,arm)
