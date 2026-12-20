"""Exercise routing, exact data layout, losses and checkpoint validation without optimizer updates."""
import pytest
import torch

from stemgenrt import specialist_exchange as link, specialist_exchange_training as train
from stemgenrt import specialist_exchange_objective as cost, specialist_exchange_data as data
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
    monkeypatch.setattr(data,"BLOCK",4096)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(511)
        a = None if arm=="parent" else link.Exchange(arm)
        if a is not None:
            for m in a.update:
                torch.nn.init.normal_(m.weight,std=.1)
        dry = torch.randn(1,2,8192)*.03
        ref = torch.randn(1,4,2,8192)*.03
        history = []
        rows = data._capture(base,dry,ref,start,lambda:history.append(True))
        assert len(history)==3
        assert rows[0].shape[1]==(8192-start)//128+1+int(start>0)
        assert torch.equal(rows[-1],ref[...,start:])
        assert torch.equal(rows[-2],dry[...,start:])
        y,state = stream.render(base,a,torch.nn.functional.pad(dry,(0,128)),stream.begin(base,1,a))
        for grad in (True,False):
            z = data.predict(base,rows,a,batched_grad=grad)
            torch.testing.assert_close(z,y[...,start+128:],atol=2.e-5,rtol=2.e-4)
            assert torch.equal(z[:,3],dry[...,start:]-((z[:,0]+z[:,1])+z[:,2]))


@pytest.mark.parametrize("arm",link.ARMS)
def test_losses_backpropagate_to_adapters_only(arm,base):
    g = torch.Generator().manual_seed(3)
    dry = torch.randn(2,2,2176,generator=g)*.03
    ref = torch.randn(2,4,2,2176,generator=g)*.02
    a = link.Exchange(arm)
    rows = data._capture(base,dry,ref,128,lambda:None)
    original = data.predict(base,rows,batched_grad=True)
    learner = data.predict(base,rows,a,batched_grad=True)
    assert torch.equal(original,learner)
    prepared = cost.targets(original,rows[-1],rows[-2])
    loss,natural,physical = cost.objective(learner,prepared)
    torch.testing.assert_close(loss,.8*natural+.2*physical)
    loss.backward()
    assert all(x.grad is None for m in base.values() for x in m.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in a.parameters())
    assert all(z.weight.grad.norm()>0 for z in a.update)


@pytest.mark.parametrize("silence",[True,False])
@pytest.mark.parametrize("size",[2048,4096,65536])
def test_reference_is_an_exact_optimum(silence,size):
    g = torch.Generator().manual_seed(237)
    refs = torch.randn((2,4,2,size),generator=g)*float(not silence)
    x = refs.sum(1)
    pred = refs.clone().requires_grad_()
    objective = cost.targets(refs,refs,x)
    loss,*_ = cost.objective(pred,objective)
    loss.backward()
    assert loss==0 and torch.isfinite(pred.grad).all() and not pred.grad.abs().max()
    loss,*_ = cost.objective(pred+.001,objective)
    assert torch.isfinite(loss) and loss>0


def test_uniformly_stronger_error_costs_more():
    x = torch.linspace(-1.,1.,steps=2048).expand(4,4,2,2048)
    samples = torch.zeros_like(x)
    ready = cost.targets(x,samples,samples.sum(1))
    previous = -1.
    for a in (0.,.1,.25,.5,.8,1.,2.):
        v = float(cost.objective(x*a,ready)[0])
        assert v>previous
        previous = v


@pytest.mark.parametrize("kind",data.KINDS)
def test_solo_and_mute_use_actual_stems(kind):
    z = {k:torch.full((2,data.LENGTH),float(i+1)) for i,k in enumerate(data.ROLES)}
    z["mixture"] = torch.full_like(z["drums"],10.5)
    a,b = data.example(z,(kind,))
    if kind=="natural":
        assert torch.equal(a[0],z["mixture"])
        assert torch.equal(b[0],torch.stack([z[k] for k in data.ROLES]))
    else:
        name,mode = kind.split("_")
        assert torch.equal(a[0],z[name] if mode=="solo" else z["mixture"]-z[name])
        for i,k in enumerate(data.ROLES):
            if (k==name)==(mode=="solo"):
                assert torch.equal(b[0,i],z[k])
            else:
                assert not b[0,i].count_nonzero()


@pytest.mark.parametrize("name",["Artist A","ArtIst--A"," A R T I S T   A", "Ärtist A"])
def test_disjoint(name):
    a = [dict(artist="artistA",id="test-p")]
    with pytest.raises(ValueError):
        data.disjoint(a,[dict(artist=name,id="test-q")])
    with pytest.raises(ValueError):
        data.disjoint(a,[dict(artist="different",id="test-p")])
    assert data.disjoint(a,[dict(artist="Other",id="test-q")])==(1,1)


def test_training_schedule():
    values = [cost.learning_rate(i) for i in range(1,cost.STEPS+1)]
    assert values.index(max(values))==cost.RAMP-1 and values[-1]==cost.END
    assert values[:40]==sorted(values[:40])
    assert values[39:]==sorted(values[39:],reverse=True)
    for step in (True,0,-1,1121,10.):
        with pytest.raises(ValueError):
            cost.learning_rate(step)


def test_never_update_without_a_registered_gpu(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES","")
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    p = {"gpu_uuid":"GPU-unavailable"}
    for func,args in ((train.new,()),(train.update,(None,None,None,1)),(train.fit,("h",None,None)),
                      (data.load_peers,()),(data.capture,(None,None,None)),(data.prepare,(None,)),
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
    digest = checkpoint._atomic_save(path,dict(contents=state,sha256=train.seal(state)))
    assert train.checked(path,digest,"p")["step"]==0
    for h,p in ((digest,"x"),("a","p")):
        with pytest.raises(ValueError):
            train.checked(path,h,p)
    state["student"]["current"]["weights"][0]=42
    assert train.seal(state)!=train.seal(train.checked(path,digest,"p"))
    before = train.seal(state)
    state["step"] = 1
    other = checkpoint._atomic_save(path,dict(contents=state,sha256=before))
    with pytest.raises(ValueError):
        train.checked(path,other,"p")
    with pytest.raises(ValueError):
        train.seal({"loss":float("nan")})
