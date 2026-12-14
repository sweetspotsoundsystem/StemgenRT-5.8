"""Exercise routing, exact data layout, losses and checkpoint validation without optimizer updates."""
import pytest
import torch

from stemgenrt import mask_competition as link, mask_competition_training as train
from stemgenrt import specialist_exchange_objective as cost, mask_competition_data as data
from stemgenrt import specialist_exchange_stream as stream
from stemgenrt.banded import BandSeparator
from stemgenrt.specialist import SpecialistSeparator

@pytest.fixture(scope="module")
def base():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4281)
        peers = {k:SpecialistSeparator(source=k) for k in ("drums","bass")}
        peers["vocals"] = BandSeparator()
        for v in peers.values():
            v.eval().requires_grad_(False)
        return peers


@pytest.mark.parametrize("arm",(*link.ARMS,"parent"))
@pytest.mark.parametrize("start",[0,128,384,4096,4224,4992])
def test_cached_adaptation_matches_complete_audio(arm,start,base,monkeypatch):
    monkeypatch.setattr(data.base,"BLOCK",4096)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(511)
        a = None if arm=="parent" else link.Competition(arm)
        if a is not None:
            for m in a.update:
                torch.nn.init.normal_(m.weight,std=.1)
        dry = torch.randn(1,2,8192)*.03
        ref = torch.randn(1,4,2,8192)*.03
        history = []
        rows = data._cache(base,dry,ref,start,lambda:history.append(True))
        assert len(history)==3
        assert rows[0].shape[1]==(8192-start)//128+1
        assert torch.equal(rows[-1],ref[...,start:])
        assert torch.equal(rows[-2],dry[...,start:])
        y,state = link.render(base,a,torch.nn.functional.pad(dry,(0,128)),stream.begin(base,1,a))
        for cues in (None,link.stereo(rows[3])):
            z = data.predict(base,rows,a,cues=cues)
            torch.testing.assert_close(z,y[...,start+128:],atol=2.e-5,rtol=2.e-4)
            assert torch.equal(z[:,3],dry[...,start:]-((z[:,0]+z[:,1])+z[:,2]))


@pytest.mark.parametrize("arm",link.ARMS)
def test_losses_backpropagate_to_adapters_only(arm,base):
    g = torch.Generator().manual_seed(3)
    dry = torch.randn(2,2,2176,generator=g)*.03
    ref = torch.randn(2,4,2,2176,generator=g)*.02
    a = link.Competition(arm)
    rows = data._cache(base,dry,ref,128,lambda:None)
    original = data.predict(base,rows)
    learner = data.predict(base,rows,a)
    assert torch.equal(original,learner)
    prepared = cost.targets(original,rows[-1],rows[-2])
    loss,natural,physical = cost.objective(learner,prepared)
    torch.testing.assert_close(loss,.8*natural+.2*physical)
    loss.backward()
    assert all(x.grad is None for m in base.values() for x in m.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in a.parameters())
    assert all(z.weight.grad.norm()>0 for z in a.update)


def test_never_update_without_a_registered_gpu(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES","")
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    p = {"gpu_uuid":"GPU-unavailable"}
    for func,args in ((train.new,()),(train.update,(None,None,None,1)),(train.fit,("h",None,None)),
                      (data.load_peers,()),(data.capture,(None,None,None)),(data.prepare,(None,0)),
                      (train.restore,(None,"","",""))):
        with pytest.raises(RuntimeError):
            func(p,*args)


def test_early_stop_overrides_initialization(tmp_path):
    flag = tmp_path/"stop"
    flag.touch()
    with pytest.raises(SystemExit):
        train.new(dict(stop_files=[str(flag)],gpu_uuid="GPU-unavailable"))


def test_robust_snapshot_seal(tmp_path):
    tensors = {k:{"weights":torch.arange(5,dtype=torch.float32)} for k in train.ARMS}
    state = dict(schema=link.SCHEMA,parents=data.RELEASE,step=0,plan_sha256="p",
                 history=[],student=tensors,ema=tensors,adam=tensors)
    path = tmp_path/"synthetic.pt"
    from stemgenrt import checkpoint
    digest = checkpoint._atomic_save(path,dict(contents=state,sha256=train.engine.seal(state)))
    assert train.checked(path,digest,"p")["step"]==0
    for h,p in ((digest,"x"),("a","p")):
        with pytest.raises(ValueError):
            train.checked(path,h,p)
    state["student"]["joint"]["weights"][0]=42
    assert train.engine.seal(state)!=train.engine.seal(train.checked(path,digest,"p"))
    before = train.engine.seal(state)
    state["step"] = 1
    other = checkpoint._atomic_save(path,dict(contents=state,sha256=before))
    with pytest.raises(ValueError):
        train.checked(path,other,"p")
    with pytest.raises(ValueError):
        train.engine.seal({"loss":float("nan")})


def catalogue():
    rows = [dict(id=f"track-{i}",artist=f"artist-{i}",frames=data.LENGTH*24) for i in range(70)]
    return dict(fit_songs=rows,forbidden_artists={"held"},excluded={r["id"]:[[0,200000]] for r in rows},
               schedule=[dict(id=r["id"],offset=300000) for r in rows])


def test_every_training_crop_and_donor():
    import collections
    original = catalogue()
    schedule = data.schedule(original)
    assert schedule==data.schedule(original) and len(schedule)==1120
    order = data.order(schedule)
    assert order==data.order(schedule) and len(order)==2240
    for i in range(data.SHARDS):
        block = schedule[i*280:(i+1)*280]
        assert set(collections.Counter(r["artist"] for r in block).values())=={4}
        controls = [r["donor"] for r in block if r["donor"] is not None]
        assert set(controls)==set(range(i*280,(i+1)*280,2))
        for j in range(data.PASSES):
            at = data.BATCHES*i+j*140
            ids = order[at:at+140]
            assert sorted(k for pair in ids for k in pair)==list(range(i*280,(i+1)*280))
            for a,b in ids:
                assert schedule[a]["donor"] is None and schedule[b]["donor"] is not None
                assert len({schedule[v]["artist"] for v in (a,b,schedule[b]["donor"])})==3
    for i in range(70):
        artist = [r for r in schedule if r["artist"]==f"artist-{i}"]
        assert len(artist)==16
        assert collections.Counter(r["view"] for r in artist)=={**{k:1 for k in data.KINDS[1:]},"fade":4,"cut":4}
        values = sorted(r["offset"] for r in artist)
        assert all(v%128==0 and v>=200000 and (v>=300000+data.LENGTH or v+data.LENGTH<=300000) for v in values)
        assert all(y-x>=data.LENGTH for x,y in zip(values,values[1:]))


@pytest.mark.parametrize("kind",["too_short","forbidden","missing"])
def test_reject_training_overlap(kind):
    p = catalogue()
    if kind=="too_short":
        p["fit_songs"][0]["frames"]=data.LENGTH*4
    elif kind=="forbidden":
        p["forbidden_artists"].add("artist-2")
    else:
        p["fit_songs"].pop()
    with pytest.raises(ValueError):
        data.schedule(p)


def decks():
    a = torch.ones(2,data.LENGTH)
    b = torch.zeros_like(a)
    return (a,torch.stack((a,b,b,b))),(b,torch.stack((b,a,b,b)))


@pytest.mark.parametrize("kind",data.MODES)
def test_master_and_stems_receive_the_same_fader(kind):
    a,b = decks()
    mix,x = data.transition(a,b,kind)
    other,y = data.transition(b,a,kind)
    assert torch.equal(mix,x[0]) and torch.equal(other,x[1])
    assert torch.equal(y[1],mix) and torch.equal(y[0],other)
    assert not torch.count_nonzero(x[2:])
    torch.testing.assert_close(mix.square()+other.square(),torch.ones_like(mix),atol=2.e-7,rtol=1.e-7)
    assert torch.equal(mix[:,:data.WARM],a[0][:,:data.WARM])
    assert torch.equal(x[...,-1],b[1][...,-1])
    if kind=="cut":
        point = data.WARM+63
        assert torch.all(mix[:,:point]==1.) and not torch.count_nonzero(mix[:,point:])
    else:
        assert torch.all(mix[:,1:]<=mix[:,:-1])
        assert torch.allclose(mix[:,data.WARM+32768],torch.full((2,),.5**.5),atol=2.e-5)


@pytest.mark.parametrize("kind",["future","shape","dtype","grad","missing"])
def test_invalid_deck(kind):
    a,b = decks()
    if kind=="shape":
        b=(b[0][...,:-1],b[1])
    if kind=="grad":
        a[0].requires_grad_()
    if kind=="dtype":
        b=(b[0].double(),b[1])
    if kind=="missing":
        b=b[:1]
    with pytest.raises(ValueError):
        data.transition(a,b,kind if kind=="future" else "fade")


def test_recovery_at_shard_boundary(tmp_path):
    import json
    doc={"plan_sha256":"abc","device":"cuda:0"}
    for i in range(4):
        items=[dict(index=k,sha256=str(k)) for k in range(i*280,(i+1)*280)]
        entry=doc|dict(shard=i,clips=items,sha256=train.engine.seal(items))
        (tmp_path/f"features-{i}.json").write_text(json.dumps(entry))
    codes=[train.signature(tmp_path,"abc",x) for x in [0,1,560,561,1120,1121,1680,2240]]
    assert len(set(codes))==5 and codes[1]==codes[2] and codes[3]==codes[4] and codes[5]==codes[6]
    file=tmp_path/"features-2.json"
    bad=json.loads(file.read_text())
    bad["clips"][4]["sha256"]="different"
    file.write_text(json.dumps(bad))
    assert train.signature(tmp_path,"abc",1120)==codes[3]
    with pytest.raises(ValueError):
        train.signature(tmp_path,"abc",1121)


def test_optimizer_schedule_and_contract():
    rates = [train.learning_rate(k) for k in range(1,2241)]
    assert rates[-1]==.0002 and rates.index(max(rates))==79
    assert rates[:80]==sorted(rates[:80])
    assert rates[79:]==sorted(rates[79:],reverse=True)
    assert train.TEST_STEPS==(2,1121)
    assert train.CONFIG["optimizer_updates"]==6720 and train.CONFIG["repeated_updates"]==6
    for k in (0,False,2241,1.):
        with pytest.raises(ValueError):
            train.learning_rate(k)
