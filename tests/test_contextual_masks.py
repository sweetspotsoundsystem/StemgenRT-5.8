"""Synthetic contextual mask and message routing checks. No training data or updates."""
import pytest
import torch

from stemgenrt import contextual_masks as m, contextual_masks_data as data
from stemgenrt import specialist_exchange_stream as stream
from stemgenrt import contextual_masks_evaluation as evaluation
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
        net = m.ContextMasks(arm)
        for output in net.update:
            torch.nn.init.normal_(output.weight,std=.12)
        return net.eval().requires_grad_(False)


def mock(n=2,hops=3):
    generator = torch.Generator().manual_seed(3155)
    draw = lambda *shape:torch.randn(*shape,generator=generator)
    features = tuple(draw(n,hops,k,w) for k,w in zip(m.bands.BANDS,m.bands.WIDTHS,strict=True))
    masks = tuple(.2*draw(n,hops,513,4) for _ in range(3))
    spectrum = torch.complex(draw(n,2,hops,513),draw(n,2,hops,513))
    return features,masks,spectrum


@pytest.mark.parametrize("arm",m.ARMS)
def test_geometry_and_neutrality(arm):
    net = m.ContextMasks(arm)
    spec = m.inspect_adapter(net,arm)
    assert spec["parameters"]==6764 and spec["added_dense_macs_per_hop"]==772672
    assert spec["additional_state_floats"]==spec["lookahead_added_samples"]==0
    assert spec["peer_codes"]==(arm!="local") and spec["peer_activity"]==(arm!="open")
    features,masks,spectrum = mock()
    y = net(masks,m.mask.stereo(spectrum),features,m.gates(masks,spectrum))
    assert all(torch.equal(a,b) for a,b in zip(masks,y,strict=True))


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("changed",[0,1,2])
@pytest.mark.parametrize("field",["context","mask"])
@torch.no_grad()
def test_private_and_shared_codes(arm,changed,field):
    net = adapter(arm)
    features,masks,spectrum = mock()
    cues = m.mask.stereo(spectrum)
    activity = m.gates(masks,spectrum)
    assert all((v==1).all() for v in activity)
    before = net(masks,cues,features,activity)
    changed_arg = list(features if field=="context" else masks)
    changed_arg[changed] = -changed_arg[changed]
    h,v = (changed_arg,masks) if field=="context" else (features,changed_arg)
    after = net(v,cues,h,activity)
    for i,(x,y) in enumerate(zip(before,after,strict=True)):
        assert torch.equal(x,y)==(arm=="local" and changed!=i)


@pytest.mark.parametrize("i",[0,1,2])
@pytest.mark.parametrize("arm",m.ARMS)
def test_band_projection_only_changes_bins_in_its_own_partition(i,arm):
    net = adapter(arm)
    features,masks,s = mock(hops=2)
    cues = m.mask.stereo(s)
    gates = m.gates(masks,s)
    old = net(masks,cues,features,gates)
    band = 5
    lo,hi = m.bands.EDGES[i][band:band+2]
    features[i][:,1,band]*=-1.
    new = net(masks,cues,features,gates)
    for j,(a,b) in enumerate(zip(old,new,strict=True)):
        assert torch.equal(a[:,0],b[:,0])
        assert torch.equal(a[:,:,:lo],b[:,:,:lo]) and torch.equal(a[:,:,hi:],b[:,:,hi:])
        assert torch.equal(a[:,1,lo:hi],b[:,1,lo:hi])==(j!=i and arm=="local")


@pytest.mark.parametrize("level",[0.,1.e-8,1.e-4,.01,.1,1.,1.e3])
@pytest.mark.parametrize("source",[0,1,2])
def test_guard_keeps_a_single_active_specialist_even_with_uncertain_mask(level,source):
    h,masks,s = mock()
    s = s*level
    for i in range(3):
        if source!=i:masks[i].zero_()
    gates = m.gates(masks,s)
    assert all(torch.equal(v,torch.zeros_like(v)) for v in gates)
    for arm in ("joint","local"):
        changed = adapter(arm)(masks,m.mask.stereo(s),h,gates)
        assert all(torch.equal(u,v) for u,v in zip(changed,masks,strict=True))


@pytest.mark.parametrize("fraction",[0.,.000199,.001,.003,.02,.9,.98,.999999,1.])
def test_activity_depends_on_source_and_inverse(fraction):
    features,masks,s = mock()
    masks[0].zero_()
    masks[0][...,::2]=fraction**.5
    expected = m.confidence(torch.tensor(min(fraction,(1.-fraction**.5)**2)))
    y = m.gates(masks,s)
    torch.testing.assert_close(y[0],torch.full_like(y[0],float(expected)))
    for a,b in zip(y,m.gates(masks,torch.view_as_real(s),export=True),strict=True):
        torch.testing.assert_close(a,b)


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("kind",["zero","one"])
def test_exact_frequency_identity_even_for_open_arm(arm,kind):
    h,masks,s = mock()
    for x in masks:
        x[:,:,7].zero_()
        if kind=="one":x[:,:,7,::2]=1.
    updated = adapter(arm)(masks,m.mask.stereo(s),h,m.gates(masks,s))
    for a,b in zip(updated,masks,strict=True):
        assert torch.equal(a[:,:,7],b[:,:,7])
        assert not torch.equal(a,b)


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("n,hops",[(1,1),(2,5),(1,15)])
@torch.no_grad()
def test_recurrence_and_chunk_equivalence(peers,arm,n,hops):
    parent = stream.begin(peers,n)
    dry = torch.randn(n,2,hops*128)*.05
    release,ref = stream.render(peers,None,dry,parent)
    net = m.StreamingContext(peers,adapter(arm))
    neutral = m.StreamingContext(peers,m.ContextMasks(arm))
    same,copy = neutral(dry)
    assert torch.equal(release,same)
    assert all(torch.equal(a,b) for a,b in zip(copy,ref,strict=True))
    whole,state = net(dry)
    assert len(state)==13 and torch.equal(whole,net(dry,*net.initial_state(n))[0])
    for i,v in enumerate(state):
        if i not in (3,8,12):assert torch.equal(v,ref[i])
    init = net.initial_state(n)
    pieces = []
    for segment in dry.split(128,-1):
        out,init = net(segment,*init)
        pieces.append(out)
    torch.testing.assert_close(whole,torch.cat(pieces,-1),atol=1.e-5,rtol=1.e-4)
    for x,y in zip(state,init,strict=True):torch.testing.assert_close(x,y,atol=3.e-5,rtol=3.e-4)


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("start",[0,128,384,512,768,2176])
@torch.no_grad()
def test_correct_overlap_through_the_cache(peers,arm,start,monkeypatch):
    monkeypatch.setattr(data.base,"BLOCK",512)
    x = torch.randn(2,2,25*128)*.05
    y = torch.randn(2,4,2,25*128)*.02
    rows = data._cache(peers,x,y,start,lambda:None)
    assert len(rows)==10 and rows[4].shape[-1]==x.size(-1)-start+128
    assert all(v.shape[1]==rows[3].size(2) for v in rows[5:8])
    assert torch.equal(rows[-2],x[...,start:]) and torch.equal(rows[-1],y[...,start:])
    neutral = m.StreamingContext(peers,m.ContextMasks(arm))
    net = adapter(arm)
    for split,readout in ((neutral,None),(m.StreamingContext(peers,net),net)):
        expected = split.separate(x,512)[...,start:]
        direct = data.predict(peers,rows,readout)
        torch.testing.assert_close(direct,expected,rtol=2.e-5,atol=2.e-6)


@pytest.mark.parametrize("n",[1,2])
@torch.no_grad()
def test_shared_waveforms_and_all_states_match_independent_execution(n,peers):
    adapters = {k:adapter(k) for k in m.ARMS}
    state = {k:stream.begin(peers,n) for k in ("release",*m.ARMS)}
    for size in (256,128,512):
        dry = torch.randn(n,2,size)*.07
        wave,after = evaluation.step(peers,adapters,dry,state)
        evaluation.reference._audit_step(peers,adapters,dry,state,wave,after,playback=m.render)
        state = after


@pytest.mark.parametrize("fault",["shape","dtype","n","gate","bins","trained","missing","masks","carrier"])
def test_invalid_bindings(fault):
    h,v,s = mock()
    cues = m.mask.stereo(s)
    gates = list(m.gates(v,s))
    h=list(h)
    if fault=="shape":h[0]=h[0][...,:-1]
    if fault=="dtype":h[1]=h[1].double()
    if fault=="n":h[2]=h[2][1:]
    if fault=="gate":gates[2]=gates[2][:,:-1]
    if fault=="bins":h[0]=h[0][:,:,:17]
    if fault=="trained":h[0].requires_grad_(True)
    if fault=="missing":h.pop()
    if fault=="masks":v=v[:2]
    if fault=="carrier":cues=cues[:,:,:512]
    with pytest.raises(ValueError):
        adapter("joint")(v,cues,h,gates)
