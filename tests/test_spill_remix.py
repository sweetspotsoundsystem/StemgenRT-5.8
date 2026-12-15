"""Synthetic filter and message routing checks. No training data or updates."""
import pytest
import torch

from stemgenrt import spill_remix as m, spill_remix_data as data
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
        net = m.SpillRemix(arm)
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
    model = m.SpillRemix(arm)
    info = m.inspect_adapter(model,arm)
    assert info["parameters"]==165464 and info["additional_state_floats"]==1240
    assert info["added_dense_macs_per_hop"]==298624 and not info["lookahead_added_samples"]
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
    assert not filters.any()
    y[:,role]=0.
    moved = net(bands,dry,y)
    if role==3:
        assert not moved.any()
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
    bound = m.limits().repeat(4)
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
    release = m.StreamingRemix(peers,m.SpillRemix(arm))
    original = release.separate(dry,512)[...,start:]
    assert torch.equal(original,data.predict(peers,rows))
    chosen = adapter(arm)
    direct = m.StreamingRemix(peers,chosen).separate(dry,512)[...,start:]
    cached = data.predict(peers,rows,chosen)
    assert cached.messages.shape==(2,(dry.size(-1)-start)//128-2,3,2,24)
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
            m.SpillRemix("future")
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
    from stemgenrt import spill_remix_evaluation as play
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


@pytest.mark.parametrize("private",[False,True])
@pytest.mark.parametrize("recipient",range(3))
def test_matching_topics_with_and_without_communication(private,recipient):
    ids = [[(i,k) for k in range(2)] for i in range(3)]
    left,right = m.receive(ids,recipient,private)
    for (speaker,channel),neighbor in zip((left,right),((recipient-1)%3,(recipient+1)%3),strict=True):
        assert speaker==(recipient if private else neighbor)
        assert m.PAIRS[m.TOPICS[speaker][channel]]==tuple(sorted((neighbor,recipient)))


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("sender",range(3))
@pytest.mark.parametrize("channel",[0,1])
def test_single_report_has_one_recipient(arm,sender,channel):
    dry,y,x = mock(2,6)
    net = adapter(arm)
    before = net(x,dry,y)
    start = m.MESSAGE*channel
    net.speak[sender].bias[start:start+m.MESSAGE]+=3.
    after = net(x,dry,y)
    receiver = sender if arm=="local" else (sender+2-channel)%3
    for i in range(3):
        assert torch.equal(before[:,:,:,i],after[:,:,:,i])==(i!=receiver)


@pytest.mark.parametrize("frames",[4,7,16])
@pytest.mark.parametrize("arm",m.ARMS)
def test_label_free_predictions_and_boundary_alignment(arm,frames):
    extended,base,x = mock(2,frames+1)
    model = adapter(arm)
    dry = extended[...,128:]
    f,messages = model.exchange(x,extended,base)
    prediction = data.predict(None,(*x,base,extended,dry,None),model)
    assert torch.equal(prediction.waveform,m.apply_filters(dry,base[...,128:],base[...,:128],f,model.window))
    for i in range(3):
        for k in range(2):
            assert torch.equal(prediction.messages[:,:,i,k],messages[i][k][:,2:-1])
    assert prediction.messages.abs().max()<=1
    other = data.predict(None,(*x,base,extended,dry,torch.randn_like(base)),model)
    assert torch.equal(prediction.messages,other.messages)
    assert torch.equal(prediction.waveform,other.waveform)


def test_directed_controls_identical_for_same_weights():
    dry,y,x = mock(2,6)
    joint,free,local = [adapter(k) for k in ("joint","latent","local")]
    for key,v in joint.state_dict().items():
        assert torch.equal(v,free.state_dict()[key]) and torch.equal(v,local.state_dict()[key])
    weights,spoken = joint.exchange(x,dry,y)
    assert torch.equal(weights,free(x,dry,y))
    local_weights,private = local.exchange(x,dry,y)
    assert not torch.equal(weights,local_weights)
    assert all(torch.equal(a,b) for q,r in zip(spoken,private,strict=True) for a,b in zip(q,r,strict=True))


@pytest.mark.parametrize("hops",[1,3,8])
@torch.no_grad()
def test_diagnostics_leave_playback_unchanged(peers,hops):
    from stemgenrt import spill_remix_evaluation as play
    arms = {k:adapter(k) for k in m.ARMS}
    initial = play.begin(peers,arms,1)
    messages = {k:[] for k in m.ARMS}
    signal = mock(1,hops)[0]
    y,s = play.step(peers,arms,signal,initial)
    z,t = play.step(peers,arms,signal,initial,audit=True,messages=messages)
    for k in y:
        assert torch.equal(y[k],z[k])
        assert all(torch.equal(a,b) for a,b in zip(s[k],t[k],strict=True))
    assert all(xs[0].shape==(1,hops,3,2,24) for xs in messages.values())
