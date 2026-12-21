"""Synthetic live latency, playback, spectral and state checks. No optimizer updates."""
import pytest
import torch

from stemgenrt import hop_remix as m, hop_remix_data as data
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
        net = m.HopRemix(arm)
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
    net = m.HopRemix(arm)
    info = m.inspect_adapter(net,arm)
    assert info["parameters"]==11280 and info["added_dense_macs_per_hop"]==380928
    assert info["state_floats"]==[2048,4608] and info["additional_state_floats"]==6656
    assert info["live_input"] and not info["file_playback"]
    assert info["pending_samples"]==(0 if arm=="trailing" else 128)
    assert info["hop_samples"]==info["graph_alignment_samples"]==128
    assert info["flush_hops"]==1 and info["algorithmic_latency_samples"]==256
    assert info["lookahead_added_samples"]==info["added_buffer_samples"]==0
    assert info["sample_rate"]==44100 and max(info["offsets"])==0
    x,base,_ = mock()
    init = net.initial(3)
    y,*state = net(x,base,*init)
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
    y = net(x,base,*init)[0]
    other = base.clone()
    other[:,4:,:,128*index:128*(index+1)] = 0.
    alt = net(x,other,*init)[0]
    assert torch.equal(alt[...,:128*index],y[...,:128*index])
    assert torch.equal(y,alt)==(arm=="trailing")
    assert torch.equal(y[:,3],x-((y[:,0]+y[:,1])+y[:,2]))
    torch.testing.assert_close(net(-x,-base,*init)[0],-y,rtol=1.e-5,atol=1.e-7)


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
    assert rows[4].shape==(2,2,dry.size(-1)-start+1024)
    assert torch.equal(rows[4][...,1024:],rows[-2])
    assert torch.equal(rows[-1],y[:,:4,:,start:])
    release = m.StreamingRemix(peers,m.HopRemix(arm))
    monkeypatch.setattr(data,"DEVICE",torch.device("cpu"))
    data.check(rows,2,dry.size(-1)-start)
    damaged = list(rows)
    damaged[3] = rows[3].clone()
    damaged[3][0,7,0,1] += 1.
    with pytest.raises(ArithmeticError):
        data.check(damaged,2,dry.size(-1)-start)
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
        out,states = net(piece,*states)
        parts.append(out)
    y = torch.cat(parts,-1)
    mix = ((y[:,0]+y[:,1])+y[:,2])+y[:,3]
    expected = torch.nn.functional.pad(x,(128,0))[...,:x.size(-1)]
    torch.testing.assert_close(mix,expected,rtol=1.e-6,atol=1.e-7)
    assert mix[member,0].abs().argmax().item()==(position+1)*128+31
    torch.testing.assert_close(net(x[1-member:2-member])[0],y[1-member:2-member],atol=2.e-5,rtol=2.e-4)


@pytest.mark.parametrize("hops",[1,5,16])
@torch.no_grad()
def test_shared_paths_match_independent_streaming(hops,peers):
    from stemgenrt import hop_remix_evaluation as play
    models = {k:adapter(k) for k in m.ARMS}
    state = play.begin(peers,models,1)
    dry = mock(1,hops)[0]
    for piece in (dry,-dry,dry*0.):
        out,state = play.step(peers,models,piece,state,audit=True)
        assert tuple(out)==play.metrics.METHODS
        for k in m.ARMS:
            assert torch.equal(state[k][13][...,-128:],out["release"][...,-128:])
            assert all(torch.equal(x,y) for x,y in zip(state[k][:13],state["release"],strict=True))


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("scale",[0.,1.e-10,1.e-5,.1,2.])
@pytest.mark.parametrize("strength",[-10.,-.2,0.,.4,1.,10.])
@pytest.mark.parametrize("role",range(3))
def test_both_limits_and_taper(arm,scale,strength,role):
    dry,_,old = mock(2,8)
    x,p = dry*scale,old*scale
    proposed = p.clone()
    proposed[:,role] += strength*x
    result = m.protect(x,p,proposed,m.constants()["edges"],arm)
    assert torch.isfinite(result).all()
    for edge in (0,127):
        assert torch.equal(p[...,edge::128],result[...,edge::128])
    for ref,ratio in ((0.,m.specification(arm)["max_power_ratio"]),(x[:,None],1.)):
        original = m.frames((p-ref).double()).square().sum((-1,-2))
        output = m.frames((result-ref).double()).square().sum((-1,-2))
        assert torch.all(output<=original*ratio*10.**(.025/10.)+1.e-30)


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("target",range(4))
@pytest.mark.parametrize("silent",[False,True])
def test_perfect_solo_or_silence_stays_perfect(arm,target,silent):
    net = adapter(arm)
    dry,base,_ = mock()
    if silent:
        dry.zero_()
    base[:,:4].zero_()
    base[:,target] = dry
    out = net(dry,base,*net.initial(3))[0]
    assert torch.equal(out,base[:,:4])


@pytest.mark.parametrize("index",range(32))
def test_broadcast_and_group_are_inverse(index):
    w = torch.zeros(1,2,32,5)
    w[:,:,index] = index+1
    spread = m.bank.spread(w)
    assert spread.shape==(1,2,256,5)
    assert (spread[0,0,:,0]!=0.).sum()==m.bank.WIDTHS[index//8]
    assert torch.equal(m.bank.group(spread),w)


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
                context[:,1:] if fault=="context" else context)


@pytest.mark.parametrize("start",[0,128,896,1023,1025,4096])
def test_require_complete_history(peers,start):
    x,base,_ = mock(2,32)
    with pytest.raises(ValueError):
        data._cache(peers,x,base[:,:4],start,lambda:None)


@pytest.mark.parametrize("field",["edges","pairs","coordinates","window","weights","arm","missing"])
def test_reject_altered_network(field):
    net = adapter("joint")
    if field=="weights":
        net.layers[0].weight[0,0] = float("inf")
    elif field=="arm":
        net.arm = "later"
    elif field=="missing":
        del net.layers[1]
    else:
        getattr(net,field).view(-1)[0] += 1
    with pytest.raises(ValueError):
        m.inspect_adapter(net,"joint")
