"""Synthetic matrix mask and message routing checks. No training data or updates."""
import pytest
import torch

from stemgenrt import matrix_masks as m, matrix_masks_data as data
from stemgenrt import specialist_exchange_stream as stream
from stemgenrt import matrix_masks_evaluation as evaluation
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
        net = m.MatrixMasks(arm)
        for output in net.update:
            torch.nn.init.normal_(output.weight,std=.12)
        return net.eval().requires_grad_(False)


def mock(n=2,hops=3):
    generator = torch.Generator().manual_seed(3155)
    draw = lambda *shape:torch.randn(*shape,generator=generator)
    masks = tuple(.2*draw(n,hops,513,4) for _ in range(3))
    spectrum = torch.complex(draw(n,2,hops,513),draw(n,2,hops,513))
    return masks,spectrum


@pytest.mark.parametrize("arm",m.ARMS)
def test_geometry_and_neutrality(arm):
    net = m.MatrixMasks(arm)
    spec = m.inspect_adapter(net,arm)
    assert spec["parameters"]==1332 and spec["added_dense_macs_per_hop"]==677160
    assert spec["additional_state_floats"]==spec["lookahead_added_samples"]==0
    assert spec["use_peer_masks"]==(arm!="local") and spec["peer_activity"]
    assert spec["stereo_matrix"]==(arm!="diagonal")
    masks,spectrum = mock()
    y = net(masks,*m.evidence(masks,spectrum))
    for (direct,cross),original in zip(y,m.mask.tensors(masks),strict=True):
        assert torch.equal(direct,original) and cross.count_nonzero()==0


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("changed",[0,1,2])
@torch.no_grad()
def test_private_and_shared_codes(arm,changed):
    net = adapter(arm)
    masks,spectrum = mock()
    cues = m.evidence(masks,spectrum)
    assert all((v==1).all() for v in cues[1])
    before = net(masks,*cues)
    alt = list(masks)
    alt[changed] = -alt[changed]
    after = net(alt,*cues)
    for i,(x,y) in enumerate(zip(before,after,strict=True)):
        assert torch.equal(x[0],y[0])==(arm=="local" and changed!=i)
        if arm=="diagonal":assert x[1].count_nonzero()==y[1].count_nonzero()==0
        else:assert torch.equal(x[1],y[1])==(arm=="local" and changed!=i)


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("level",[1.e-7,.01,1.,20.])
@torch.no_grad()
def test_mirrored_mask_and_channel_symmetry(arm,level):
    net = adapter(arm)
    v,x = mock()
    x = level*x
    alternate = tuple(torch.cat((q[...,2:],q[...,:2]),-1) for q in v)
    before = net(v,*m.evidence(v,x))
    after = net(alternate,*m.evidence(alternate,x.flip(1)))
    for u,w in zip(before,after,strict=True):
        for a,b in zip(u,w,strict=True):torch.testing.assert_close(a,b.flip(3),atol=2.e-7,rtol=2.e-6)


@pytest.mark.parametrize("level",[0.,1.e-8,1.e-4,.01,.1,1.,1.e3])
@pytest.mark.parametrize("source",[0,1,2])
def test_guard_keeps_a_single_active_specialist_even_with_uncertain_mask(level,source):
    v,s = mock()
    s = s*level
    for i in range(3):
        if source!=i:v[i].zero_()
    evidence = m.evidence(v,s)
    assert all(torch.equal(x,torch.zeros_like(x)) for x in evidence[1])
    for arm in m.ARMS:
        changed = adapter(arm)(v,*evidence)
        for (direct,cross),base in zip(changed,m.mask.tensors(v),strict=True):
            assert torch.equal(direct,base) and cross.count_nonzero()==0


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("kind",["zero","one"])
def test_exact_frequency_identity(arm,kind):
    masks,s = mock()
    for x in masks:
        x[:,:,7].zero_()
        if kind=="one":x[:,:,7,::2]=1.
    updated = adapter(arm)(masks,*m.evidence(masks,s))
    for (a,c),b in zip(updated,m.mask.tensors(masks),strict=True):
        assert torch.equal(a[...,7,:],b[...,7,:]) and c[...,7,:].count_nonzero()==0
        assert not torch.equal(a,b)


@pytest.mark.parametrize("ear",[0,1])
@pytest.mark.parametrize("gain",[0.,1.e-5,.001,.1,1.])
def test_silent_channel_and_release_ramp(ear,gain):
    v,s = mock()
    s[:,ear] = gain*s[:,1-ear]
    support = m.support(s)
    exported = m.support(torch.view_as_real(s),export=True)
    assert torch.equal(exported,support)
    expected = min(1.,gain*gain/((1.+gain*gain)*m.MIN_EAR))
    torch.testing.assert_close(support[...,ear,0],torch.full_like(support[...,ear,0],expected))
    if gain==0.:
        updated = adapter("joint")(v,*m.evidence(v,s))
        for _,cross in updated:assert cross[:,:,:,ear].count_nonzero()==0


@pytest.mark.parametrize("ear",[0,1])
@pytest.mark.parametrize("value",[.2+0j,1j,-1+2j,.0001-.002j])
def test_one_bin_cancellation_and_nonzero_opposite_carrier(ear,value):
    # The ear is active elsewhere, but its coefficient vanishes at bin k.
    v,s = mock(n=1,hops=1)
    s[:,ear,:,27]=0.
    s[:,1-ear,:,27]=value
    for q in v:q[:,:,27,:] = q.new_tensor([.5,0.,.5,0.])
    raw = torch.ones(1,1,513,2,4)
    raw[...,3] = -.5
    direct = m.apply_matrix(v[0],raw,torch.ones(1,1,1,1),m.support(s),True)
    stereo = m.apply_matrix(v[0],raw,torch.ones(1,1,1,1),m.support(s))
    def output(coeff):
        weights = tuple(m.mask.tensors(coeff))
        return stream.coefficients(weights,s)[0,0,ear,0,27].item()
    assert output(direct)==0.
    expected = m.LIMIT*complex(torch.tanh(torch.tensor(1.)).item(),torch.tanh(torch.tensor(-.5)).item())
    assert output(stereo)==pytest.approx(expected*value,rel=2.e-6)


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("channels",["stereo","mono","invert","zero"])
def test_matrix_product_matches_independent_complex_einsum(arm,channels):
    v,s = mock()
    if channels=="mono":s[:,1]=s[:,0]
    if channels=="invert":s[:,1]=-s[:,0]
    if channels=="zero":s.zero_()
    pairs = adapter(arm)(v,*m.evidence(v,s))
    for pair in pairs:
        a,b = [torch.view_as_complex(z.contiguous())[:,:,0] for z in pair]
        matrix = torch.stack((torch.stack((a[:,:,0],b[:,:,0]),2),torch.stack((b[:,:,1],a[:,:,1]),2)),2)
        expected = torch.einsum("btijw,bjtw->bitw",matrix,s)
        actual = stream.coefficients(pair,s)[:,0]
        explicit = stream.coefficients(pair,torch.view_as_real(s),export=True)[:,0]
        torch.testing.assert_close(actual,expected)
        torch.testing.assert_close(explicit,torch.view_as_real(expected))


@pytest.mark.parametrize("arm",m.ARMS)
def test_finite_gradients_in_both_branches(arm):
    masks,s = mock()
    net = adapter(arm).requires_grad_(True)
    outputs = net(masks,*m.evidence(masks,s))
    terms = [torch.view_as_real(stream.coefficients(pair,s)).square().mean() for pair in outputs]
    derivatives = torch.autograd.grad(sum(terms),tuple(net.parameters()))
    assert all(torch.isfinite(z).all() and z.abs().sum()>0. for z in derivatives)


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("n,hops",[(1,1),(2,5),(1,15)])
@torch.no_grad()
def test_recurrence_and_chunk_equivalence(peers,arm,n,hops):
    parent = stream.begin(peers,n)
    dry = torch.randn(n,2,hops*128)*.05
    release,ref = stream.render(peers,None,dry,parent)
    net = m.StreamingMatrix(peers,adapter(arm))
    neutral = m.StreamingMatrix(peers,m.MatrixMasks(arm))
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
    monkeypatch.setattr(data.prior.base,"BLOCK",512)
    x = torch.randn(2,2,25*128)*.05
    y = torch.randn(2,4,2,25*128)*.02
    rows = data.prior._cache(peers,x,y,start,lambda:None)
    assert len(rows)==7 and rows[4].shape[-1]==x.size(-1)-start+128
    assert torch.equal(rows[-2],x[...,start:]) and torch.equal(rows[-1],y[...,start:])
    neutral = m.StreamingMatrix(peers,m.MatrixMasks(arm))
    net = adapter(arm)
    for split,readout in ((neutral,None),(m.StreamingMatrix(peers,net),net)):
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


@pytest.mark.parametrize("fault",["shape","dtype","n","gate","bins","trained","missing","masks","carrier","level","length","support"])
def test_invalid_bindings(fault):
    v,s = mock()
    cues = m.mask.stereo(s)
    gates = list(m.gates(v,s))
    if fault=="shape":gates[1]=gates[1][...,:0]
    if fault=="dtype":gates[1]=gates[1].double()
    if fault=="n":gates[0]=gates[0][1:]
    if fault=="gate":gates[2]=gates[2][:,:-1]
    if fault=="bins":cues=cues[:,:,:17]
    if fault=="trained":gates[2].requires_grad_(True)
    if fault=="missing":gates.pop()
    if fault=="masks":v=v[:2]
    if fault=="carrier":cues=cues[:,:,:512]
    support = m.support(s)
    if fault=="level":support=support.double()
    if fault=="length":support=support[...,:1,:]
    if fault=="support":support.requires_grad_(True)
    with pytest.raises(ValueError):
        adapter("joint")(v,cues,gates,support)
