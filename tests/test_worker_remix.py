"""Synthetic live latency, playback, spectral and state checks. No optimizer updates."""
import pytest
import torch

from stemgenrt import worker_remix as m, worker_remix_data as data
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
        net = m.WorkerRemix(arm)
        torch.nn.init.normal_(net.layers[-1].weight,std=.07)
        return net.eval().requires_grad_(False)


def mock(n=3,hops=4):
    rng = torch.Generator().manual_seed(460)
    dry = torch.randn(n,2,128*hops,generator=rng)*.1
    wave = torch.randn(n,3,2,128*hops,generator=rng)*.03
    y = stream.combine(dry,wave.unbind(1))
    extra = torch.randn(n,4,2,128*hops,generator=rng)*.03
    return dry,torch.cat((y,extra),dim=1),wave


@pytest.mark.parametrize("arm",m.ARMS)
def test_identity_and_cost(arm):
    net = m.WorkerRemix(arm)
    info = m.inspect_adapter(net,arm)
    assert info["parameters"]==49296 and info["added_dense_macs_per_hop"]==420352
    assert info["state_floats"]==[2048,4608] and info["additional_state_floats"]==6656
    assert info["live_input"] and not info["file_playback"]
    assert info["pending_samples"]==128
    assert info["worker_states"]==[2,7,11] and info["worker_widths"]==[192,160,192]
    assert info["worker_conditioning"]==(arm!="blind")
    assert info["inline_alignment_samples"]==127 and info["inline_delay_samples"]==255
    assert info["hop_samples"]==info["graph_alignment_samples"]==128
    assert info["flush_hops"]==1 and info["algorithmic_latency_samples"]==256
    assert info["lookahead_added_samples"]==info["added_buffer_samples"]==0
    assert info["sample_rate"]==44100 and max(info["offsets"])==0
    x,base,_ = mock()
    init = net.initial(3)
    y,*state = net(x,base,*init,torch.randn(3,5,m.VALUES))
    assert torch.equal(y,base[:,:4])
    assert all(not h.any() for h in init)
    assert [h.shape for h in state]==[h.shape for h in init]


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("split",range(1,13))
@torch.no_grad()
def test_later_calls_cannot_change_any_earlier_output(arm,split,peers):
    net = m.StreamingRemix(peers,adapter(arm))
    x = mock(1,13)[0]
    end = 128*split
    changed = x.clone()
    changed[...,end:] = .25-changed[...,end:]*2.
    original = net(x)[0]
    other = net(changed)[0]
    assert torch.equal(original[...,:end],other[...,:end])
    torch.testing.assert_close(net(x[...,:end])[0],original[...,:end],rtol=2.e-4,atol=2.e-5)
    replay = net(x[...,end:],*net(x[...,:end])[1])[0]
    torch.testing.assert_close(replay,original[...,end:],rtol=2.e-4,atol=2.e-5)


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("index",range(8))
def test_current_pending_contributions(arm,index):
    net = adapter(arm)
    x,base,_ = mock(2,9)
    init = net.initial(2)
    memory = torch.randn(2,10,m.VALUES)
    y = net(x,base,*init,memory)[0]
    other = base.clone()
    other[:,4:,:,128*index:128*(index+1)] = 0.
    alt = net(x,other,*init,memory)[0]
    assert torch.equal(alt[...,:128*index],y[...,:128*index])
    assert not torch.equal(y,alt)
    assert torch.equal(y[:,3],x-((y[:,0]+y[:,1])+y[:,2]))
    torch.testing.assert_close(net(-x,-base,*init,memory)[0],-y,rtol=1.e-5,atol=1.e-7)


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("batch",[1,2])
@pytest.mark.parametrize("hops",[1,3,13,20])
def test_reset_and_chunk_equivalence(arm,batch,hops,peers):
    model = m.StreamingRemix(peers,adapter(arm))
    x = mock(batch,hops)[0]
    long,state = model(x)
    assert len(state)==15
    original,ref = stream.render(peers,None,x,stream.begin(peers,batch))
    assert all(torch.equal(a,b) for a,b in zip(state[:13],ref,strict=True))
    assert torch.equal(state[13][...,-128:],original[...,-128:])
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
@pytest.mark.parametrize("start",[1024,2432,2560,2816,4224])
@torch.no_grad()
def test_cache_recovers_waveform_and_features(arm,start,peers,monkeypatch):
    monkeypatch.setattr(data.base,"BLOCK",512)
    dry,y,_ = mock(2,41)
    rows = data._cache(peers,dry,y[:,:4],start,lambda:None)
    assert rows[0].shape==(2,(dry.size(-1)-start+1024)//128,544)
    assert rows[2].shape==(2,2,dry.size(-1)-start+1024)
    assert torch.equal(rows[2][...,1024:],rows[-2])
    assert torch.equal(rows[-1],y[:,:4,:,start:])
    release = m.StreamingRemix(peers,m.WorkerRemix(arm))
    monkeypatch.setattr(data,"DEVICE",torch.device("cpu"))
    data.check(rows,2,dry.size(-1)-start)
    damaged = list(rows)
    damaged[1] = rows[1].clone()
    damaged[1][0,7,0,1] += 1.
    with pytest.raises(ArithmeticError):
        data.check(damaged,2,dry.size(-1)-start)
    with pytest.raises(ArithmeticError):
        data.check((rows[0][:,1:],*rows[1:]),2,dry.size(-1)-start)
    with pytest.raises(ArithmeticError):
        data.check((rows[0]+3.,*rows[1:]),2,dry.size(-1)-start)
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


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("position",[0,1,2,3,6,10])
@pytest.mark.parametrize("member",[0,1])
def test_exact_delay_and_independent_streams(arm,position,member,peers):
    net = m.StreamingRemix(peers,adapter(arm))
    states = net.initial_state(2)
    x = torch.zeros(2,2,12*128)
    x[member,0,position*128+31] = .7
    x[member,1,position*128+32] = -.7
    parts=[]
    for piece in x.split(128,-1):
        out,states = net.process_inline(piece,*states)
        parts.append(out)
    y = torch.cat(parts,-1)
    mix = ((y[:,0]+y[:,1])+y[:,2])+y[:,3]
    expected = torch.nn.functional.pad(x,(127,0))[...,:x.size(-1)]
    torch.testing.assert_close(mix,expected,rtol=1.e-6,atol=1.e-7)
    assert mix[member,0].abs().argmax().item()==position*128+127+31
    torch.testing.assert_close(torch.zeros_like(y[1-member:2-member]),y[1-member:2-member],atol=2.e-5,rtol=2.e-4)


@pytest.mark.parametrize("hops",[1,5,16])
@torch.no_grad()
def test_shared_paths_match_independent_streaming(hops,peers):
    from stemgenrt import worker_remix_evaluation as play
    models = {k:adapter(k) for k in m.ARMS}
    state = play.begin(peers,models,1)
    dry = mock(1,hops)[0]
    for piece in (dry,-dry,dry*0.):
        out,state = play.step(peers,models,piece,state,audit=True)
        assert tuple(out)==play.metrics.METHODS
        for k in m.ARMS:
            assert torch.equal(state[k][13][...,-128:],out["release"][...,-128:])
            assert all(torch.equal(x,y) for x,y in zip(state[k][:13],state["release"],strict=True))


@pytest.mark.parametrize("fault",["size","past","context","dtype","channels","missing","partial","batch"])
def test_refuse_incompatible_shapes(fault,peers):
    dry,base,_ = mock()
    net = adapter("joint")
    past,context = net.initial(3)
    with pytest.raises(ValueError):
        if fault=="size":
            live = m.StreamingRemix(peers,net)
            live(dry,*live.initial_state(3)[:-1])
        elif fault=="batch":
            net.initial(False)
        else:
            net(dry.double() if fault=="dtype" else dry[:,:1] if fault=="channels" else
                dry[...,:129] if fault=="partial" else dry,base[:,:4] if fault=="missing" else base,
                past[...,1:] if fault=="past" else past,
                context[:,1:] if fault=="context" else context,torch.randn(3,5,m.VALUES))


@pytest.mark.parametrize("start",[0,128,896,1023,1025,4096])
def test_require_complete_history(peers,start):
    x,base,_ = mock(2,32)
    with pytest.raises(ValueError):
        data._cache(peers,x,base[:,:4],start,lambda:None)


@pytest.mark.parametrize("field",["edges","pairs","coordinates","window","weights","arm","missing","projection","second"])
def test_reject_altered_network(field):
    net = adapter("joint")
    if field=="weights":
        net.layers[0].weight[0,0] = float("inf")
    elif field=="projection":
        net.projection[0].weight[0,0] = float("nan")
    elif field=="second":
        del net.projection[1]
    elif field=="arm":
        net.arm = "later"
    elif field=="missing":
        del net.layers[1]
    else:
        getattr(net,field).view(-1)[0] += 1
    with pytest.raises(ValueError):
        m.inspect_adapter(net,"joint")



@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("which",range(3))
@pytest.mark.parametrize("when",[0,3,8])
def test_worker_state_reaches_only_its_current_and_subsequent_hops(arm,which,when):
    net = adapter(arm)
    x,base,_ = mock(2,8)
    source = torch.randn(2,9,m.VALUES,generator=torch.Generator().manual_seed(103))
    changed = source.clone()
    start = sum(m.WIDTHS[:which])
    changed[0,when,start:start+m.WIDTHS[which]] += 1.
    init = net.initial(2)
    before = net(x,base,*init,source)
    after = net(x,base,*init,changed)
    assert all(torch.equal(a[1],b[1]) for a,b in zip(before,after,strict=True))
    earliest = 128*max(0,when-1)
    assert torch.equal(before[0][...,:earliest],after[0][...,:earliest])
    assert torch.equal(before[0],after[0])==(arm=="blind")
    for a,b in zip(net.condition(source),net.condition(changed),strict=True):
        assert torch.equal(a[:,when+1:],b[:,when+1:])


@pytest.mark.parametrize("hops",[1,3,11,24])
def test_blind_has_exact_short_model_output(hops):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(117)
        blind = adapter("blind")
        prior = m.short.HopRemix("joint")
        prior.layers.load_state_dict(blind.layers.state_dict())
        x,base,_ = mock(2,hops)
        state = tuple(torch.randn_like(v) for v in blind.initial(2))
        hidden = torch.randn(2,hops+1,544)
        actual = blind(x,base,*state,hidden)
        for a,b in zip(actual,prior(x,base,*state),strict=True):
            assert torch.equal(a,b)


@pytest.mark.parametrize("hops",[1,2,4,17])
@torch.no_grad()
def test_summaries_match_the_actual_one_hop_state(peers,hops):
    x,_,_ = mock(2,hops+1)
    _,_,_,prev = m.original(peers,x[...,:128],stream.begin(peers,2))
    memory,_,_,end = m.original(peers,x[...,128:],prev)
    assert memory.shape==(2,hops+1,544)
    assert torch.equal(memory[:,0],m.last_layer(prev))
    assert torch.equal(memory[:,-1],m.last_layer(end))
    for j,hop in enumerate(x[...,128:].split(128,dim=-1)):
        states = stream.render(peers,None,hop,prev)[1]
        summaries,_,_,prev = m.original(peers,hop,prev)
        assert torch.equal(summaries[:,1],m.last_layer(states))
        torch.testing.assert_close(summaries,memory[:,j:j+2],atol=4.e-5,rtol=3.e-4)


@pytest.mark.parametrize("invalid",[(2,4,544),(2,6,544),(2,5,543),(1,5,544),(2,544)])
def test_reject_unaligned_memory(invalid):
    x,base,_ = mock(2,4)
    net = adapter("joint")
    with pytest.raises(ValueError):
        net(x,base,*net.initial(2),torch.zeros(invalid))


@pytest.mark.parametrize("length",[1,127,129,256])
def test_live_api_requires_exact_hops(peers,length):
    net = m.StreamingRemix(peers,adapter("joint"))
    with pytest.raises(ValueError):
        net.process_inline(torch.zeros(2,2,length))
