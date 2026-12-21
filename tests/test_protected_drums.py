"""Check all paths on initialized models and synthetic tensors. No fitting."""
import pytest
import torch

from stemgenrt import protected_drums as guard
from stemgenrt import specialist_exchange as link, specialist_exchange_stream as stream
from stemgenrt.specialist import SpecialistSeparator
from stemgenrt.banded import BandSeparator


@pytest.fixture(scope="module")
def peers():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        p = {k:SpecialistSeparator(source=k) for k in ("drums","bass")}
        p["vocals"] = BandSeparator()
        for m in p.values():
            m.eval().requires_grad_(False)
        stream.verify(p)
        return p


def nonzero(arm):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(209)
        model = link.Exchange(arm)
        for layer in model.update:
            torch.nn.init.normal_(layer.weight,std=.12)
        return model



def mock(count=3,frames=3,scale=1.):
    rng = torch.Generator().manual_seed(729)
    x = torch.randn(count,2,128*frames,generator=rng)*scale
    sources = torch.randn(count,3,2,128*frames,generator=rng)*scale
    return x,stream.combine(x,sources.unbind(1))


def check(dry,base,out):
    assert torch.equal(out[:,3],dry-((out[:,0]+out[:,1])+out[:,2]))
    for target in (0.,dry[:,None].double()):
        a,b = [guard.energy(guard.blocks(z.double()-target)) for z in (base,out)]
        assert torch.all(b<=a*guard.AUDIT)
    assert torch.isfinite(out).all()
    for k in (0,127):
        assert torch.equal(out[...,k::128],base[...,k::128])


def test_cost_and_message_equivalence(peers):
    model = nonzero("current")
    info = guard.inspect_adapter(model,"current")
    assert info["added_dense_macs_per_hop"]==725792
    assert info["additional_state_floats"]==256 and info["lookahead_added_samples"]==0
    assert info["training_parameters"]==28704
    x = torch.randn(2,2,1024)
    inputs,*_ = stream.analyze(peers,x,stream.begin(peers,2))
    joint,_ = model(inputs)
    expected = guard.drum_features(model,inputs)
    assert torch.equal(joint[0],expected)
    for peer in (1,2):
        changed = [t.clone() for t in inputs]
        changed[peer].zero_()
        assert not torch.equal(guard.drum_features(model,changed),expected)


@pytest.mark.parametrize("batch",[1,3])
@pytest.mark.parametrize("hops",[1,2,5,17])
def test_equivalent_to_two_complete_forward_passes(peers,batch,hops):
    a = nonzero("current")
    model = guard.ProtectedDrums(peers,a)
    x = torch.randn(batch,2,hops*128)*.06
    state = model.initial_state(batch)
    assert len(state)==14 and state[-1].shape==(batch,1,2,128)
    for current in (x,-x,torch.zeros_like(x)):
        before = list(state[:13])
        raw,s = stream.render(peers,None,current,before)
        alt = list(before)
        alt[3] = state[13]
        joint,after = stream.render(peers,a,current,alt)
        mix = torch.cat((before[0][...,-128:],current),-1)[...,:current.size(-1)]
        predicted = guard.protect(mix,raw,joint[:,0],guard.envelope())
        out,state = model(current,*state)
        assert all(torch.equal(x,y) for x,y in zip(state[:13],s,strict=True))
        assert torch.equal(after[3],state[13])
        assert torch.equal(predicted,out)
        assert torch.equal(out[:,1:3],raw[:,1:3])
        check(mix,raw,out)


@pytest.mark.parametrize("size",[1,127,128,129,2048,3169])
def test_original_zero_model_and_flush(size,peers):
    model = guard.ProtectedDrums(peers,link.Exchange("current"))
    x = torch.randn(1,2,size)
    y = model.separate(x,128)
    other = stream.StreamingExchange(peers,link.Exchange("current")).separate(x,128)
    assert y.shape==(1,4,2,size) and torch.equal(y,other)
    assert torch.equal(y[:,3],x-((y[:,0]+y[:,1])+y[:,2]))
    torch.testing.assert_close(y,model.separate(x,512),atol=2.e-5,rtol=2.e-4)


@pytest.mark.parametrize("alpha",[-2.,-.1,0.,.3,1.,100.])
@pytest.mark.parametrize("magnitude",[1.e-7,1.e-3,1.,100.])
def test_quadratic_against_double_bisection(alpha,magnitude):
    x,y = mock(frames=6,scale=magnitude)
    a = guard.blocks(x)
    d = guard.blocks(y[:,0]*alpha)
    proposed = guard.step_limit(a,d).double()
    radius = guard.energy(a.double())*(1+guard.RADIUS)
    lo = torch.zeros_like(radius)
    hi = torch.ones_like(lo)
    for _ in range(48):
        half = .5*(lo+hi)
        good = guard.energy(a.double()+half[...,None,None]*d.double())<=radius
        lo,hi = torch.where(good,half,lo),torch.where(good,hi,half)
    torch.testing.assert_close(proposed,lo,atol=1.e-6,rtol=2.e-5)


@pytest.mark.parametrize("mode",["drums","all"])
@pytest.mark.parametrize("scale",[1.e-7,.001,1.,100.])
@pytest.mark.parametrize("level",[0.,.001,.1,10.])
def test_protection_against_physical_outputs(mode,scale,level):
    x,y = mock(count=12,frames=9,scale=scale)
    proposal = y+level*scale*torch.randn_like(y)
    if mode=="drums":
        out = guard.protect(x,y,proposal[:,0],guard.envelope())
        assert torch.equal(y[:,1:3],out[:,1:3])
    else:
        out = guard.protect_all(x,y,proposal,guard.envelope())
    check(x,y,out)
    if level:
        assert not torch.equal(y[:,0],out[:,0])


@pytest.mark.parametrize("role",range(4))
@pytest.mark.parametrize("mode",["drums","all"])
def test_perfect_isolation_is_a_fixed_point(role,mode):
    x,proposal = mock()
    truth = torch.zeros_like(proposal)
    truth[:,role]=x
    if mode=="drums":
        out = guard.protect(x,truth,proposal[:,0],guard.envelope())
    else:
        out = guard.protect_all(x,truth,proposal,guard.envelope())
    assert torch.equal(out,truth)


def test_nonfinite_proposal_falls_back_to_original():
    x,y = mock()
    proposal = torch.full_like(x,float("nan"))
    assert torch.equal(guard.protect(x,y,proposal,guard.envelope()),y)


@pytest.mark.parametrize("mode",["local","previous"])
def test_reject_wrong_arm_and_state(peers,mode):
    with pytest.raises(ValueError):
        guard.ProtectedDrums(peers,link.Exchange(mode))
    model = guard.ProtectedDrums(peers,nonzero("current"))
    with pytest.raises(ValueError):
        model(torch.randn(1,2,128),*model.initial_state(1)[:13])


def test_reject_unregistered_training(tmp_path,monkeypatch):
    from stemgenrt import protected_drums_training as fit
    import json
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES","")
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    plan = tmp_path/"plan.json"
    plan.write_text(json.dumps(dict(gpu_uuid="GPU-none",stop_files=[])))
    with pytest.raises(RuntimeError):
        fit.fit_family(plan,"invalid",tmp_path/"records")
    with pytest.raises(ValueError):
        fit.load_protected(plan,"invalid","invalid")


def test_an_underflowed_silence_cannot_accept_a_new_signal():
    original = torch.zeros(1,2,128)
    assert guard.within(original,original).all()
    assert not guard.within(original,original+1.e-23).any()
    assert not guard.within(original,original+float("nan")).any()


@pytest.mark.parametrize("hops",[1,4,11])
@torch.no_grad()
def test_shared_waveforms_match_all_full_playbacks(peers,hops):
    from stemgenrt import mask_competition, protected_drums_playback as play
    joint = mask_competition.Competition("joint")
    for layer in joint.update:
        torch.nn.init.normal_(layer.weight,std=.15)
    models = dict(current=nonzero("current"),local=nonzero("local"),joint=joint)
    state = {k:stream.begin(peers,1) for k in play.RAW}
    for t in range(3):
        x = torch.randn(1,2,hops*128)*.1
        if t==2:
            x.zero_()
        raw,after = play.raw_step(peers,models,x,state)
        play.check_step(peers,models,x,state,raw,after)
        if t==1:
            altered = dict(raw,joint=raw["joint"]+.01)
            with pytest.raises(ArithmeticError):
                play.check_step(peers,models,x,state,altered,after)
        state = after


@pytest.mark.parametrize("start",[0,128,88064])
def test_legacy_energy_and_waveform_equivalence(start):
    from stemgenrt import protected_drums_playback as play, protected_drums_evaluation as trial
    length = play.base.SAMPLES+start
    x,truth = mock(1,length//128,.03)
    raw = {k:stream.combine(x,(truth[:,:3]+torch.randn_like(truth[:,:3])*.01).unbind(1)) for k in play.RAW}
    mixed = play.variants(x,raw)
    for i,k in enumerate(play.metric.SUBSETS):
        for j in range(3):
            assert torch.equal(mixed[k][:,j],raw["current" if i&(1<<j) else "release"][:,j])
    m = play.measurements(x,truth,mixed,start,vocal_levels=True)
    assert max(max(a) for a in m["bounds"].values())<=guard.AUDIT
    assert m["vocal_energy"]["drums_safe"]==m["vocal_energy"]["release"]
    for name,table in m["switching"].items():
        assert max(table["change_energy"],0.)==table["change_energy"]
        current = m["whole"]["error"][name]
        base = m["whole"]["error"]["release"]
        for width in play.metric.INTERVALS:
            item = table["intervals"][str(width)]
            assert 0<=item["improved"]+item["equal"]<=play.base.SAMPLES//width
            total = sum(item["error"])
            best = min(base[0]+base[3],current[0]+current[3])
            assert total<=best+1.e-8
            if width==play.base.SAMPLES:
                assert total==pytest.approx(best)
    signals = {k:v[...,start:] for k,v in raw.items()}
    dry,y = x[...,start:],truth[...,start:]
    ref = dict(input=play.base.digest([x]),aligned=play.base.digest([dry,y]),
               outputs={k:play.base.digest([v]) for k,v in signals.items()},
               whole=play.band_eval.energies(dry,y,signals,play.base.SAMPLES),
               first=play.band_eval.energies(dry,y,signals,4096))
    def record(a):
        return dict(panel="studio",index=1,root="collection",artist="band",offsets=[0,1],cuts=[dict(natural=a)])
    trial.compare(record(m),record(ref),play.RAW)
    with pytest.raises(ArithmeticError):
        trial.compare(record(m),record(ref|dict(input="other")),play.RAW)
    with pytest.raises(ArithmeticError):
        trial.compare(record(m),record(ref|dict(aligned="other")),play.RAW)
    ref["whole"]["error"]["local"][1]+=1.
    with pytest.raises(ArithmeticError):
        trial.compare(record(m),record(ref),play.RAW)
    with pytest.raises(ArithmeticError):
        play.measurements(x,truth,dict(mixed,local=raw["local"]+.01),start)


@pytest.mark.parametrize("kind",["bass","edge","overshoot"])
def test_reject_failed_protection(kind):
    from stemgenrt import protected_drums_playback as play
    dry,y = mock(1,4)
    result = {k:y.clone() for k in (*play.SAFES,"release")}
    t = result["drums_safe"]
    if kind=="edge":
        t[:,0,:,127]+=1.e-3
    elif kind=="bass":
        t[:,1,:,3]+=1.e-3
    else:
        t[:,0,:,12]+=50.
    with pytest.raises(ArithmeticError):
        play.check_protection(dry,result)


@pytest.mark.parametrize("width",[128,2048,65536])
def test_reference_only_analysis_respects_both_roles(width):
    from stemgenrt import protected_drums_playback as play
    dry = torch.zeros(1,2,65536)
    measured = torch.zeros(len(play.metric.METHODS),1,4,2,65536,dtype=torch.float64)
    values = {}
    for name in ("release","taper","drums_safe"):
        error = measured[play.metric.INDEX[name]]
        if name=="release":
            error[:,0]=1.
            error[:,3]=1.
        elif name=="taper":
            error[:,0,:,32768:]=2.
        else:
            error[:,0,:,32768:]=1.
            error[:,3,:,32768:]=1.
        values[name]=error.float()
    diag = play.switching(measured,values)
    open_case = diag["taper"]["intervals"][str(width)]
    safe = diag["drums_safe"]["intervals"][str(width)]
    assert open_case["improved"]==32768//width
    assert open_case["equal"]==int(width==65536)
    assert sum(open_case["error"])==(262144 if width==65536 else 131072)
    assert safe["improved"]==max(1,32768//width)
    assert safe["equal"]==32768//width
    assert sum(safe["error"])==131072
