"""Synthetic phase-coherent mask and message routing checks. No training data or updates."""
import pytest
import torch

from stemgenrt import coherent_masks as m, coherent_masks_data as data
from stemgenrt import specialist_exchange_stream as stream
from stemgenrt import coherent_masks_evaluation as evaluation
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
        net = m.CoherentMasks(arm)
        for output in net.update:
            torch.nn.init.normal_(output.weight,std=.12)
        return net.eval().requires_grad_(False)


def mock(n=2,hops=3):
    generator = torch.Generator().manual_seed(3155)
    draw = lambda *shape:torch.randn(*shape,generator=generator)
    masks = tuple(.2*draw(n,hops,513,4) for _ in range(3))
    spectrum = torch.complex(draw(n,2,hops,513),draw(n,2,hops,513))
    long = torch.complex(draw(n,2,hops,2049),draw(n,2,hops,2049))
    return m.observe(spectrum,long),masks,spectrum


@pytest.mark.parametrize("arm",m.ARMS)
def test_geometry_and_neutrality(arm):
    net = m.CoherentMasks(arm)
    spec = m.inspect_adapter(net,arm)
    assert spec["parameters"]==2604 and spec["added_dense_macs_per_hop"]==787968
    assert spec["additional_state_floats"]==spec["lookahead_added_samples"]==spec["additional_transforms"]==0
    assert spec["peer_codes"]==(arm!="local") and spec["peer_activity"]
    assert spec["signed_alignment"]==(arm!="magnitude")
    features,masks,spectrum = mock()
    y = net(masks,m.mask.stereo(spectrum),features,m.gates(masks,spectrum))
    assert all(torch.equal(a,b) for a,b in zip(masks,y,strict=True))


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("changed",[0,1,2])
@torch.no_grad()
def test_private_and_shared_codes(arm,changed):
    net = adapter(arm)
    features,masks,spectrum = mock()
    cues = m.mask.stereo(spectrum)
    activity = m.gates(masks,spectrum)
    assert all((v==1).all() for v in activity)
    before = net(masks,cues,features,activity)
    alt = list(masks)
    alt[changed] = -alt[changed]
    after = net(alt,cues,features,activity)
    for i,(x,y) in enumerate(zip(before,after,strict=True)):
        assert torch.equal(x,y)==(arm=="local" and changed!=i)


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("field",range(6))
def test_each_arm_reads_the_right_physical_features(arm,field):
    features,masks,spectrum = mock()
    net = adapter(arm)
    cues = m.mask.stereo(spectrum)
    activity = m.gates(masks,spectrum)
    before = net(masks,cues,features,activity)
    features[:,1,17,field] += 1.
    after = net(masks,cues,features,activity)
    for x,y in zip(before,after,strict=True):
        affected = (x!=y).any(-1)
        should = torch.zeros_like(affected)
        if field<2 or (arm=="magnitude")==(field>=4):
            should[:,1,17] = True
        assert torch.equal(affected,should)


@pytest.mark.parametrize("k",[1,2,3,4,6,9,15,30,60,124,243,510,511])
def test_between_bin_pitches_and_phase_reversal(k):
    from stemgenrt._model.dsp import asymmetric_windows
    n = torch.arange(4096,dtype=torch.float64)
    # Exercise both stereo channels and the limits of the positive-frequency range.
    delta = torch.linspace(-21.5,21.5,32,dtype=torch.float64)[:,None]
    x = torch.cos(2.*torch.pi*n*(k/1024.+delta/44100.)+delta).float().reshape(-1,2,1,4096)
    def measure(t):
        s = torch.fft.rfft(t[...,-1024:]*asymmetric_windows()[0])
        w = torch.fft.rfft(t*torch.hann_window(4096))
        obs = m.observe(s,w)
        assert torch.equal(obs,m.observe(torch.view_as_real(s),torch.view_as_real(w),export=True))
        assert torch.isfinite(obs).all()
        assert (obs[...,2:4].abs()<=obs[...,4:]+1.e-5).all()
        assert (obs[...,:2].square()+obs[...,4:].square()<=1.00001).all()
        return obs[:,:,k]
    stable = measure(x)
    x[...,-1024:] *= -1.
    flipped = measure(x)
    assert stable[...,2:4].min()>.96
    assert flipped[...,2:4].max()<0.


def test_analysis_window_constants():
    from stemgenrt._model.dsp import asymmetric_windows
    a = asymmetric_windows(dtype=torch.float64)[0]
    b = torch.hann_window(4096,dtype=torch.float64)
    n = (torch.arange(1024,dtype=torch.float64)-1024)/4096.
    center = (n*a).sum()/a.sum()
    curvature = ((n-center).square()*a).sum()/a.sum()
    assert m.GAIN==pytest.approx(float(a.sum()/b.sum()),abs=1.e-14)
    assert m.DELAY==pytest.approx(float(2.*torch.pi*center),abs=1.e-14)
    assert m.DECAY==pytest.approx(float(2.*torch.pi**2*curvature),abs=1.e-14)


def test_ambiguous_peaks_are_continuous_and_silent_frames_are_zero():
    y = torch.zeros(1,2,1,2049,dtype=torch.complex64)
    x = torch.zeros(1,2,1,513,dtype=torch.complex64)
    assert not m.observe(x,y).any()
    x[0,:,:,55] = .5
    y[0,:,:,218],y[0,:,:,222] = 1.,-1.
    a = m.observe(x,y)
    y[0,:,:,218] -= 2.e-7
    b = m.observe(x,y)
    torch.testing.assert_close(a,b,atol=2.e-6,rtol=2.e-5)
    with pytest.raises(ValueError):m.observe(x,y[...,:-1])
    with pytest.raises(ValueError):m.observe(x.real.double(),y)
    with pytest.raises(ValueError):m.observe(x,y.requires_grad_(True))


@pytest.mark.parametrize("level",[0.,1.e-8,1.e-4,.01,.1,1.,1.e3])
@pytest.mark.parametrize("source",[0,1,2])
def test_guard_keeps_a_single_active_specialist_even_with_uncertain_mask(level,source):
    h,masks,s = mock()
    s = s*level
    for i in range(3):
        if source!=i:masks[i].zero_()
    gates = m.gates(masks,s)
    assert all(torch.equal(v,torch.zeros_like(v)) for v in gates)
    for arm in m.ARMS:
        changed = adapter(arm)(masks,m.mask.stereo(s),h,gates)
        assert all(torch.equal(u,v) for u,v in zip(changed,masks,strict=True))


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("kind",["zero","one"])
def test_exact_frequency_identity(arm,kind):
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
    net = m.StreamingCoherent(peers,adapter(arm))
    neutral = m.StreamingCoherent(peers,m.CoherentMasks(arm))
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
    assert len(rows)==8 and rows[4].shape[-1]==x.size(-1)-start+128
    assert rows[5].shape==(2,rows[3].size(2),513,6)
    assert torch.equal(rows[-2],x[...,start:]) and torch.equal(rows[-1],y[...,start:])
    neutral = m.StreamingCoherent(peers,m.CoherentMasks(arm))
    net = adapter(arm)
    for split,readout in ((neutral,None),(m.StreamingCoherent(peers,net),net)):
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
    if fault=="shape":h=h[...,:-1]
    if fault=="dtype":h=h.double()
    if fault=="n":h=h[1:]
    if fault=="gate":gates[2]=gates[2][:,:-1]
    if fault=="bins":h=h[:,:,:17]
    if fault=="trained":h.requires_grad_(True)
    if fault=="missing":gates.pop()
    if fault=="masks":v=v[:2]
    if fault=="carrier":cues=cues[:,:,:512]
    with pytest.raises(ValueError):
        adapter("joint")(v,cues,h,gates)
