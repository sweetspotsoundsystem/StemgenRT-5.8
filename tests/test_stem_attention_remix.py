"""Synthetic live latency, playback, spectral and state checks. No optimizer updates."""
import pytest
import torch

from stemgenrt import stem_attention_remix as m, stem_attention_remix_data as data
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
        net = m.StemAttentionRemix(arm)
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
    net = m.StemAttentionRemix(arm)
    info = m.inspect_adapter(net,arm)
    assert info["parameters"]==31384 and info["added_dense_macs_per_hop"]==486400
    assert info["state_floats"]==[2048,4608] and info["additional_state_floats"]==6656
    assert info["live_input"] and not info["file_playback"]
    assert info["pending_samples"]==128
    assert info["worker_states"]==[2,7,11] and info["worker_widths"]==[192,160,192]
    assert info["projection_layers"]==[list(d)for d in m.PROJECTION]
    assert info["attention_slots"]==4 and info["attention_axis"]=="stems"
    assert info["cross_stem_attention"]==(arm!="local")
    assert info["attention_value"]==8 and info["attention_key"]==4 and info["zero_option"]
    assert info["added_dense_macs_per_hop"]<.06*13252672
    assert info["inline_alignment_samples"]==127 and info["inline_delay_samples"]==255
    assert info["hop_samples"]==128 and info["graph_alignment_samples"]==127
    assert info["flush_hops"]==1 and info["algorithmic_latency_samples"]==255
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
    release = m.StreamingRemix(peers,m.StemAttentionRemix(arm))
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
    from stemgenrt import stem_attention_remix_evaluation as play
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


@pytest.mark.parametrize("field",["edges","pairs","coordinates","window","weights","arm","missing","projection","second","self_only","reader"])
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
    elif field=="self_only":
        net.self_only[0,1] = True
    elif field=="reader":
        net.projection[-1] = torch.nn.Linear(32,24,bias=False)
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
    assert not torch.equal(before[0],after[0])
    a,b = net.condition(source),net.condition(changed)
    assert [torch.equal(u,v)for u,v in zip(a,b,strict=True)]==[i!=which for i in range(3)]
    # The changed state enters two adjacent messages. It cannot edit the stored band history.
    last = min(8,when+1)*128
    assert torch.equal(before[0][...,last:],after[0][...,last:])
    assert all(torch.equal(u,v) for u,v in zip(before[1:],after[1:],strict=True))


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


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("scale",[0.,1.e-6,.1,1.])
def test_limits_after_band_attention(arm,scale):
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
    limit = a.new_tensor([1. if arm=="strict" else 2.,1.])
    assert bool((b<=a*limit*(1.+m.balls.ROUND+2.e-6)+1.e-22).all())
    assert torch.equal(after[...,0],orig[...,0]) and torch.equal(after[...,-1],orig[...,-1])


def test_incompatible_cache_geometry_or_adapter(monkeypatch):
    with pytest.raises(ValueError,match="stem attention"):
        data.predict({},None,m.short.HopRemix("joint"))
    monkeypatch.setattr(m,"HISTORY",5)
    with pytest.raises(ValueError,match="cache"):
        data.validate({})


@pytest.mark.parametrize("sender",range(4))
@pytest.mark.parametrize("receiver",range(4))
@pytest.mark.parametrize("arm",m.ARMS)
def test_sender_effect_depends_on_the_receiving_slot(sender,receiver,arm):
    values = torch.zeros(2,3,5,4,m.TOKEN)
    mask = m.constants()["self_only"] if arm=="local" else None
    original,_ = m.attend(values,mask)
    values[1,1,3,sender,8] = 1.
    result,links = m.attend(values,mask)
    assert result.shape==(2,3,5,4,8) and links.shape==(2,3,5,4,5)
    assert not original.any() and not result[0].any()
    assert not result[1,0].any() and not result[1,2].any()
    assert not result[1,1,:3].any() and not result[1,1,4].any()
    assert not result[...,1:].any()
    assert torch.equal(links.sum(-1),torch.ones_like(links[...,0]))
    weight = .5 if arm=="local" and sender==receiver else 0. if arm=="local" else .2
    assert links[1,1,3,receiver,sender].item()==pytest.approx(weight)
    assert links[1,1,3,receiver,-1].item()==pytest.approx(.5 if arm=="local" else .2)
    expected = torch.tanh(torch.tensor(1.)).item()*(weight+int(sender==receiver))
    assert result[1,1,3,receiver,0].item()==pytest.approx(expected)


@pytest.mark.parametrize("slot",range(4))
def test_each_band_can_choose_a_different_sender(slot):
    t = torch.zeros(1,1,m.BANDS,4,m.TOKEN)
    t[...,slot,:4] = 2.
    t[...,0,4:8] = 1.
    t[...,1,4:8] = -1.
    t[:,:,1::2,:,4:8] *= -1.
    _,weights = m.attend(t)
    a = weights[0,0,:,slot]
    assert bool((a[::2,0]>a[::2,-1]).all() and (a[::2,-1]>a[::2,1]).all())
    assert bool((a[1::2,1]>a[1::2,-1]).all() and (a[1::2,-1]>a[1::2,0]).all())
    for i in range(4):
        if i!=slot:assert bool((weights[...,i,:]==.2).all())


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("scale",[1.e-6,.4,10.,1000.])
def test_scalar_softmax_reference_including_rejection(arm,scale):
    t = torch.randn(1,3,4,m.TOKEN,generator=torch.Generator().manual_seed(734)) * scale
    output,weights = m.attend(t,adapter(arm).self_only if arm=="local" else None)
    assert weights.isfinite().all() and (weights[...,-1]>0.).all()
    torch.testing.assert_close(weights.sum(-1),torch.ones_like(weights[...,0]))
    for band in range(3):
        slot = t[0,band].double()
        for i in range(4):
            query = slot[i,:4]
            query = query/(1.+query.square().sum()/4.).sqrt()
            actual = slot[i,8:].tanh()
            total = 1.
            addition = torch.zeros_like(actual)
            for j in range(4):
                if i!=j and arm=="local":
                    assert weights[0,band,i,j]==0.
                    continue
                key = slot[j,4:8]
                score = (query@key)/(2.*(1.+key.square().sum()/4.).sqrt())
                total = total+score.exp()
                addition = addition+score.exp()*slot[j,8:].tanh()
            torch.testing.assert_close(actual+addition/total,output[0,band,i].double(),rtol=3.e-6,atol=4.e-7)
            torch.testing.assert_close(1./total,weights[0,band,i,-1].double(),rtol=3.e-6,atol=4.e-7)


@pytest.mark.parametrize("local",[True,False])
def test_all_queries_keys_and_values_remain_active(local):
    # A derivative check on synthetic inputs only. No model update.
    t = torch.randn(3,4,m.TOKEN,generator=torch.Generator().manual_seed(69),requires_grad=True)
    output,_ = m.attend(t,m.constants()["self_only"] if local else None)
    gradient, = torch.autograd.grad(output.square().sum(),(t,))
    assert gradient.isfinite().all() and bool((gradient.abs().sum(0)>0.).all())


@pytest.mark.parametrize("seed",[17,318,1039])
def test_projection_shapes_and_shared_initialization(seed):
    with torch.random.fork_rng(devices=[]):
        networks = []
        for k in m.ARMS:
            torch.manual_seed(seed)
            networks.append(m.StemAttentionRemix(k))
    local,joint,strict = networks
    for net in (local,strict):
        assert all(torch.equal(x,y) for x,y in zip(net.parameters(),joint.parameters(),strict=True))
    props = [m.specification(k) for k in m.ARMS]
    assert props[0]|dict(arm="joint",cross_stem_attention=True)==props[1]
    assert props[2]|dict(arm="joint",max_power_ratio=2.)==props[1]
    assert props[1]["max_power_ratio"]==props[0]["max_power_ratio"]==2.
    assert props[2]["max_power_ratio"]==1.
    assert [p.in_features for p in joint.projection]==[384,320,384,28,28,28,28,32]


@pytest.mark.parametrize("role",range(4))
def test_local_level_and_stereo_fields_are_correctly_routed(role):
    net = adapter("joint")
    g = torch.Generator().manual_seed(31)
    channels = torch.randn(2,3,32,32,generator=g)
    h = torch.randn(2,3,32,24,generator=g)
    history = torch.randn(2,4,544,generator=g)
    cue = net.condition(history)
    outputs = net.tokens(h,channels,cue)
    local = channels[...,[role,4+role,8+role,24+role]]
    expected = net.projection[3+role](torch.cat([h,local],dim=-1))
    if role<3:expected += cue[role]
    torch.testing.assert_close(outputs[...,role,:],expected)


@pytest.mark.parametrize("arm",m.ARMS)
@torch.no_grad()
def test_direct_calls_preserve_the_exact_endpoint_for_all_phases(arm,peers):
    model = m.StreamingRemix(peers,adapter(arm))
    assert model.graph_alignment_samples==127 and model.algorithmic_latency_samples==255
    # Probe every offset on both channels with different signs.
    x = torch.zeros(1,2,128*3*128)
    j = torch.arange(128)
    x[0,0,j*384+j] = .40*(-1.)**j
    x[0,1,j*384+j] = -.25*(-1.)**j
    out,states = model(x)
    aligned = torch.nn.functional.pad(x,(127,0))[...,:x.size(-1)]
    assert torch.equal(out[:,3],aligned-((out[:,0]+out[:,1])+out[:,2]))
    raw,actual = m.render(peers,model.adapter,x,model.initial_state(1))
    assert torch.equal(raw[...,1:],out[...,:-1])
    assert all(torch.equal(a,b)for a,b in zip(states,actual,strict=True))
    for side in range(2):
        full = (out[0,0,side]+out[0,1,side])+out[0,2,side]+out[0,3,side]
        assert torch.equal(torch.nonzero(full.abs()>.1).flatten(),j*384+j+127)


@pytest.mark.parametrize("length",[0,31,129,False,127.0])
def test_offline_alignment_refuses_invalid_block(length,peers):
    model = m.StreamingRemix(peers,adapter("joint"))
    with pytest.raises(ValueError):
        model.separate(torch.zeros(1,2,455),length)


@pytest.mark.parametrize("arm",["local","joint","shallow"])
def test_shared_layers_still_process_frequency_ordered_bass(arm):
    # The low-band adapter shares the weight computation without
    # inheriting from HopRemix. Retain the original arithmetic.
    from stemgenrt import lowband_remix as low, hop_remix as short
    import torch.nn.functional as F
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(492)
        net = low.LowbandRemix(arm).eval()
        first,near,temporal,merge,wide,out = net.layers
        out.weight.normal_(std=.08)
        history = torch.randn_like(net.initial(2)[1])
        bands = history.size(2)
        features = torch.randn(2,11,bands,first.in_features)
        x = F.silu(first(features.index_select(2,net.order)))
        x = x+F.silu(near(short.neighborhood(x,(-1,0,1))))
        joined = torch.cat((history,x),1)
        taps = torch.cat([joined[:,j:j+11] for j in range(short.HISTORY+1)],-1)
        h = x+F.silu(merge(torch.cat((x,F.silu(temporal(taps))),-1)))
        h = h+F.silu(wide(short.neighborhood(h,(-5,-2,0,2,5))))
        expected = short.LIMIT*torch.tanh(out(h))
        actual,after = net.weights(features,history)
        assert torch.equal(expected.index_select(2,net.slot),actual)
        assert torch.equal(joined[:,11:],after) and after.is_contiguous()
