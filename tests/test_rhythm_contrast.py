"""Synthetic paired transfer checks. No training data or updates."""
import pytest
import torch

from stemgenrt import rhythm_contrast as m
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
        net = m.parent.AdaptiveRemix('joint')
        for output in net.filters:
            torch.nn.init.normal_(output.weight,std=.12)
        head = m.Transfer(arm)
        for w in head.write:
            torch.nn.init.normal_(w.weight,std=.15)
        return m.RhythmContrast(net.eval().requires_grad_(False),head).eval().requires_grad_(False)


H,K = m.H,m.K


def toy(b=2,t=5):
    rng = torch.Generator().manual_seed(613)
    def rand(*shape):
        return torch.randn(shape,generator=rng)
    c = rand(b,t,K,2,2)
    hints = rand(b,t,K,m.STRIDE,m.PARTIALS).abs()
    return (*(rand(b,t,n,w) for n,w in zip(m.VALID,m.WIDTHS,strict=True)),c,hints,torch.rand(b,t,generator=rng))


@pytest.mark.parametrize("i",range(2))
def test_instrument_band_coverage(i):
    edges = m.EDGES[i]
    expected = [next(j for j in range(len(edges)-1) if edges[j]<=k<edges[j+1]) for k in range(1,K+1)]
    assert m.bands(i).tolist()==expected
    assert max(expected)+1==m.VALID[i]


@pytest.mark.parametrize("k",range(1,K+1))
def test_harmonic_indices(k):
    lookup = m.bank().reshape(K,4,4)
    assert lookup[k-1].tolist()==[[r*h for h in range(1,5)] for r in range(4*k-2,4*k+2)]
    assert (lookup>0).all() and (lookup<2049).all()


@pytest.mark.parametrize("i",range(K))
def test_real_inverse_basis(i):
    basis = m.synthesis_basis().double()
    for j,x in enumerate((1.+0.j,1.j)):
        signal = torch.zeros(513,dtype=torch.complex128)
        signal[i+1] = x
        truth = torch.fft.irfft(signal,n=1024)[-2*H:]
        torch.testing.assert_close(basis[j*K+i],truth,atol=7.e-11,rtol=2.e-8)


def test_shuffle_uses_the_same_upper_values_without_moving_the_fundamental():
    net = adapter("joint").head
    _,_,carrier,hints,_ = toy()
    normal = m.features(carrier,hints,net.identity,net.position)
    shifted = m.features(carrier,hints,net.shifted,net.position)
    assert normal.shape[-1]==m.CUES
    assert torch.equal(normal[...,16:],shifted[...,16:])
    assert torch.equal(normal[...,0:16:4],shifted[...,0:16:4])
    assert torch.equal(normal.index_select(2,net.shifted)[...,1:16:4],shifted[...,1:16:4])
    assert torch.equal(normal.sort(2).values,shifted.sort(2).values)
    assert (net.shifted!=net.identity).all()
    assert torch.equal(net.shifted[net.shifted],net.identity)


@pytest.mark.parametrize("n",(1,4,9))
def test_control_only_changes_wiring(n):
    rows = toy(2,n)
    nets = [adapter(arm).head for arm in m.ARMS]
    common = nets[0].state_dict()
    for obj in nets:
        assert all(torch.equal(v,common[k]) for k,v in obj.state_dict().items())
    local,joint,shuffled = [obj(rows) for obj in nets]
    assert (local-joint).abs().max()>1.e-5
    assert (shuffled-joint).abs().max()>1.e-5
    assert all(v.shape==(2,n,2,2*H) for v in (local,joint,shuffled))


@pytest.mark.parametrize("arm",m.ARMS)
def test_message_use(arm):
    rows = list(toy(1,3))
    head = adapter(arm).head
    with torch.no_grad():
        head.write[1].weight.zero_()
        ref = head(rows)
        rows[1] = rows[1].flip(-1).contiguous()
        other = head(rows)
    assert torch.equal(ref,other)==(arm=="local")


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("t",(1,2,11))
def test_transfer_never_uses_future_frames(arm,t):
    rows = toy(1,t+2)
    obj = adapter(arm).head
    prior = obj(rows)
    for j,row in enumerate(rows):
        change = list(rows)
        change[j] = row.clone()
        change[j][:,t:]=0.
        assert torch.equal(obj(change)[:,:t],prior[:,:t])


@pytest.mark.parametrize("arm",m.ARMS)
def test_gate_and_symmetry(arm):
    head = adapter(arm).head
    rows = toy()
    out = head(rows)
    assert torch.count_nonzero(head((*rows[:-1],rows[-1]*0)))==0
    opposite = head((*rows[:2],-rows[2],*rows[3:]))
    assert torch.equal(out,-opposite)
    assert m.specification(arm)["added_dense_macs_per_hop"]<.06*13252672


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("n",(1,4,11))
def test_stream(peers,arm,n):
    batch = 2
    rng = torch.Generator().manual_seed(6)
    x = .03*torch.randn(batch,2,n*H,generator=rng)
    obj = adapter(arm)
    model = m.StreamingContrast(peers,obj)
    ref = m.parent.StreamingRemix(peers,obj.filters)
    initial = model.initial_state(batch)
    old,expected = ref(x,*initial[:15])
    y,after = model(x,*initial)
    assert len(after)==16 and after[-1].shape==(batch,2,H)
    assert torch.equal(y[:,2],old[:,2])
    assert all(torch.equal(a,b) for a,b in zip(expected,after[:15],strict=True))
    dry = torch.cat((initial[0][...,-H:],x),-1)[...,:n*H]
    assert torch.equal(y[:,3],dry-((y[:,0]+y[:,1])+y[:,2]))
    torch.testing.assert_close(y[:,0]+y[:,1],old[:,0]+old[:,1],rtol=0.,atol=5.e-7)
    if n>=4:
        assert not torch.equal(old[:,:2],y[:,:2])
    blocks = []
    s = initial
    for f in x.split(H,-1):
        before = [v.clone() for v in s]
        q,next_s = model(f,*s)
        assert all(torch.equal(a,b) for a,b in zip(before,s,strict=True))
        s=next_s
        blocks.append(q)
    torch.testing.assert_close(y,torch.cat(blocks,-1),atol=2.e-5,rtol=2.e-4)
    for a,b in zip(s,after,strict=True):
        torch.testing.assert_close(a,b,atol=3.e-5,rtol=3.e-4)


@pytest.mark.parametrize("n",(1,127,129,777,1783))
def test_unpadded_final_sample(peers,n):
    x = torch.rand(1,2,n)*.1
    obj = m.StreamingContrast(peers,adapter("joint"))
    y = obj.separate(x,H)
    z = obj.separate(x,4*H)
    assert y.shape==(1,4,2,n)
    torch.testing.assert_close(y,z,atol=2.e-5,rtol=2.e-4)
    assert torch.equal(y[:,3],x-((y[:,0]+y[:,1])+y[:,2]))


@pytest.mark.parametrize("arm",m.ARMS)
def test_initial_identity(peers,arm):
    raw = adapter(arm).filters
    head = m.Transfer(arm).eval().requires_grad_(False)
    m1 = m.StreamingContrast(peers,m.RhythmContrast(raw,head))
    m2 = m.parent.StreamingRemix(peers,raw)
    x = torch.randn(1,2,9*H)*.1
    y,s = m1(x)
    prior,b = m2(x)
    assert torch.equal(y,prior) and torch.count_nonzero(s[-1])==0
    assert all(torch.equal(i,j) for i,j in zip(s[:-1],b,strict=True))


@pytest.mark.parametrize("field",(*m.tables(),"identity"))
def test_tampering(field):
    v = adapter("local")
    m.inspect_adapter(v,"local")
    getattr(v.head,field).view(-1)[0]+=1
    with pytest.raises(ValueError):m.inspect_adapter(v,"local")


@pytest.mark.parametrize("j",range(5))
def test_invalid_shapes(j):
    a=list(toy())
    a[j]=a[j][:,:-1]
    with pytest.raises(ValueError):adapter("shuffle").head(a)


@pytest.mark.parametrize("k",range(13,16))
def test_state_shape(peers,k):
    m1 = m.StreamingContrast(peers,adapter("joint"))
    s=list(m1.initial_state(1))
    s[k]=s[k][...,:-1]
    with pytest.raises(ValueError):m1(torch.zeros(1,2,H),*s)


def test_neither_interchangeable_nor_trainable():
    net = adapter("joint")
    for k in ("bad","local"):
        with pytest.raises(ValueError):m.inspect_adapter(net,k)
    with pytest.raises(ValueError):m.Transfer("invalid")
    net.filters.requires_grad_(True)
    with pytest.raises(ValueError):m.inspect_adapter(net,"joint")


@pytest.mark.parametrize("n,skip",[(2,1),(6,2),(18,11),(150,121)])
@pytest.mark.parametrize("arm",m.ARMS)
@torch.no_grad()
def test_previous_frame_and_matched_cache(peers,arm,n,skip):
    from stemgenrt import rhythm_contrast_data as data
    net=adapter(arm)
    obj=m.StreamingContrast(peers,net)
    x=.08*torch.randn(2,2,n*H)
    targets=torch.randn(2,4,2,n*H)
    count=[]
    records=data._cache(peers,net.filters,x,targets,skip*H,lambda:count.append(1))
    assert count and len(records)==8 and all(v.is_contiguous() for v in records)
    assert all(v.shape[1]==n-skip+1 for v in records[:5])
    assert torch.equal(records[-1],targets[...,skip*H:])
    assert torch.equal(records[-2],x[...,skip*H:])
    y=data.predict(peers,records,net.head)
    old=data.predict(peers,records)
    assert torch.equal(old,records[5])
    assert torch.equal(y[:,2],old[:,2])
    ref=obj.separate(x,block=data.base.BLOCK)
    torch.testing.assert_close(y,ref[...,skip*H:],atol=2.e-6,rtol=2.e-5)
    parent=m.parent.StreamingRemix(peers,net.filters)
    assert torch.equal(old,parent.separate(x,block=data.base.BLOCK)[...,skip*H:])


@pytest.mark.parametrize("t",[1,2,17])
@torch.no_grad()
def test_joint_evaluation_matches_each_arm(peers,t):
    from stemgenrt import rhythm_contrast_evaluation as ev
    start=adapter("joint")
    systems={k:m.RhythmContrast(start.filters,adapter(k).head) for k in m.ARMS}
    states=ev.begin(peers,systems,1)
    for _ in range(2):
        x=torch.randn(1,2,t*H)*.2
        signals,updated,prior=ev.step(peers,systems,x,states,audit=True)
        for k,head in systems.items():
            target,expected=m.render(peers,head,x,states[k])
            assert torch.equal(signals[k],target)
            assert all(torch.equal(a,b) for a,b in zip(updated[k],expected,strict=True))
        truth=torch.randn_like(prior)
        result,peaks=ev.rhythm(signals,prior,truth,0)
        assert set(result)==set(peaks)=={"filters",*m.ARMS}
        assert max(peaks.values())<1.e-5
        states=updated
    systems["local"]=adapter("local")
    with pytest.raises(ValueError):ev.step(peers,systems,x,states)


@pytest.mark.parametrize("fault",["vocal","drum","bass","nan","wrong_arm","shape","start"])
def test_bad_pair_summary(fault):
    from stemgenrt import rhythm_contrast_evaluation as ev
    base=torch.randn(1,4,2,H)
    arms={k:base.clone() for k in ("release",*m.ARMS)}
    truth=base*.5
    if fault=="vocal":arms["joint"][:,2]+=.01
    if fault=="drum":arms["local"][:,0]+=.01
    if fault=="bass":arms["shuffle"][:,1]+=.01
    if fault=="nan":arms["joint"][:,1]=float("nan")
    if fault=="wrong_arm":arms.pop("joint")
    if fault=="shape":truth=truth[...,1:]
    with pytest.raises((ValueError,ArithmeticError)):ev.rhythm(arms,base,truth,H if fault=="start" else 0)
