"""Synthetic live latency, playback, spectral and state checks. No optimizer updates."""
import pytest
import torch

from stemgenrt import hybrid_remix as m, hybrid_remix_data as data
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
        net = m.HybridRemix(arm)
        torch.nn.init.normal_(net.layers[-1].weight,std=.07)
        torch.nn.init.normal_(net.projection[-1].weight,std=.035)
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
    net = m.HybridRemix(arm)
    info = m.inspect_adapter(net,arm)
    assert info["parameters"]==103176 and info["added_dense_macs_per_hop"]==669696
    assert info["state_floats"]==[2048,4608] and info["additional_state_floats"]==6656
    assert info["live_input"] and not info["file_playback"]
    assert info["pending_samples"]==128
    assert info["worker_states"]==[2,7,11] and info["worker_widths"]==[192,160,192]
    assert info["waveform_transfer"]==(arm!="spectral")
    assert info["filter_layers"]==[[544,96],[96,408]] and info["filter_endpoints"]==2
    assert info["filter_modes"]==["mid","side"] and info["filter_inputs"]==4
    assert info["filter_offsets"]==[-128,-64,-32,-16,-8,-4,-2,-1,0,1,2,4,8,16,32,64,128]
    assert info["waveform_macs"]==288768 and info["added_dense_macs_per_hop"]<.06*13252672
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
    release = m.StreamingRemix(peers,m.HybridRemix(arm))
    monkeypatch.setattr(data.cached,"DEVICE",torch.device("cpu"))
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
    from stemgenrt import hybrid_remix_evaluation as play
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


@pytest.mark.parametrize("field",["edges","pairs","coordinates","window","weights","arm","missing","projection","second","scale","crossfade"])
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
    assert torch.equal(before[0],after[0])==(arm=="spectral")
    a,b = net.coefficients(source),net.coefficients(changed)
    assert torch.equal(a[:,:when],b[:,:when]) and torch.equal(a[:,when+1:],b[:,when+1:])
    assert torch.equal(a,b)==(arm=="spectral")
    # The one changed summary can affect only the two adjacent blocks.
    last = min(8,when+1)*128
    assert torch.equal(before[0][...,last:],after[0][...,last:])
    assert all(torch.equal(u,v) for u,v in zip(before[1:],after[1:],strict=True))


@pytest.mark.parametrize("hops",[1,3,11,24])
def test_spectral_has_exact_short_model_output(hops):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(117)
        spectral = adapter("spectral")
        prior = m.short.HopRemix("joint")
        prior.layers.load_state_dict(spectral.layers.state_dict())
        x,base,_ = mock(2,hops)
        state = tuple(torch.randn_like(v) for v in spectral.initial(2))
        hidden = torch.randn(2,hops+1,544)
        actual = spectral(x,base,*state,hidden)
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


@pytest.mark.parametrize("tap",range(17))
@pytest.mark.parametrize("mode",[0,1])
@pytest.mark.parametrize("end",[0,1])
def test_every_tap_reads_only_the_requested_original_samples(tap,mode,end):
    net = adapter("joint")
    signal = torch.arange(384,dtype=torch.float32)-75.
    row = torch.zeros(1,1,4,2,384)
    source = (tap+end)%4
    target = (tap+mode)%3
    row[:,:,source,0] = signal
    row[:,:,source,1] = signal*(1.-2.*mode)
    coefficient = torch.zeros(1,2,2,3,68)
    coefficient[0,end,mode,target,source*17+tap] = .25
    gate = torch.tensor([[[.5,.75,1.]]])
    actual = net.motion(*row.split(128,-1),gate,coefficient)
    start = 128+m.TAPS[tap]
    expected = torch.zeros_like(actual)
    level = net.crossfade if end else 1.-net.crossfade
    changed = (.25*signal[start:start+128])*level*gate[0,0,target]
    expected[0,0,target,0] = changed
    expected[0,0,target,1] = changed*(1.-2.*mode)
    torch.testing.assert_close(actual,expected,rtol=0.,atol=0.)


@pytest.mark.parametrize("arm",m.ARMS)
def test_shared_filter_repeated_from_same_summary(arm):
    net = adapter(arm)
    x = torch.randn(2,1,544,generator=torch.Generator().manual_seed(8319))
    outputs = net.coefficients(x.expand(-1,7,-1))
    assert outputs.shape==(2,7,2,3,68)
    assert bool((outputs.abs()<=net.scale).all())
    assert bool(outputs.any())==(arm!="spectral")
    # Repeating a call must be exact. Within a dense product, BLAS can use
    # different accumulation orders for interior rows and the final tile.
    assert torch.equal(outputs, net.coefficients(x.expand(-1, 7, -1)))
    read, write = net.projection
    hidden = torch.nn.functional.linear(x.double(), read.weight.double(), read.bias.double())
    values = torch.nn.functional.linear(torch.nn.functional.silu(hidden),
                                        write.weight.double(), write.bias.double())
    expected = values.tanh().reshape(2, 1, 2, 3, 68) * net.scale.double()
    if arm == "spectral":
        expected.zero_()
    # Check every position against a single FP64 projection of each input.
    assert outputs.dtype == torch.float32
    torch.testing.assert_close(outputs.double(), expected.expand_as(outputs),
                               rtol=0., atol=torch.finfo(torch.float32).eps)

    # A single nonzero power-of-two weight per output removes reduction
    # roundoff, so sharing across all seven positions must be bitwise exact.
    for layer in net.projection:
        layer.weight.zero_()
        layer.bias.zero_()
        index = torch.arange(layer.out_features)
        layer.weight[index, index % layer.in_features] = .5
    exact = net.coefficients(x.expand(-1, 7, -1))
    assert bool(exact.any()) == (arm != "spectral")
    assert torch.equal(exact[0], exact[1]) == (arm == "spectral")
    assert torch.equal(exact, exact[:, :1].expand_as(exact))
    assert net.crossfade[0]==0 and net.crossfade[-1]==1
    assert torch.all(net.crossfade[1:]>net.crossfade[:-1])
    torch.testing.assert_close(net.crossfade+net.crossfade.flip(0),torch.ones(128),atol=1.e-7,rtol=0.)


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("scale",[0.,1.e-6,.1,1.])
def test_limits_after_adding_both_corrections(arm,scale):
    net = adapter(arm)
    net.projection[-1].bias.mul_(8.).add_(.4)
    net.projection[-1].weight.mul_(6.)
    dry,base,_ = mock(2,17)
    dry,base = scale*dry,scale*base
    memory = torch.randn(2,18,544,generator=torch.Generator().manual_seed(940))
    y,_,_ = net(dry,base,*net.initial(2),memory)
    orig = m.frames(base[:,:3].double())
    after = m.frames(y[:,:3].double())
    mix = m.frames(dry[:,None].double())
    a,b = (m.balls.energies(v,mix) for v in (orig,after))
    limit = a.new_tensor([1. if arm=="local" else 2.,1.])
    assert bool((b<=a*limit*(1.+m.balls.ROUND+2.e-6)+1.e-22).all())
    assert torch.equal(after[...,0],orig[...,0]) and torch.equal(after[...,-1],orig[...,-1])


def test_incompatible_cache_geometry_or_adapter(monkeypatch):
    with pytest.raises(ValueError,match="hybrid"):
        data.predict({},None,m.short.HopRemix("joint"))
    monkeypatch.setattr(m,"HISTORY",5)
    with pytest.raises(ValueError,match="cache"):
        data.validate({})
