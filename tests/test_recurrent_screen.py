"""Fixed inputs exercise gradients and causal inference. No optimization."""
import copy

import pytest
import torch

from stemgenrt import recurrent_screen as screen
from stemgenrt import band_state_remix as live
from stemgenrt import specialist_exchange_stream as stream
from stemgenrt.specialist import SpecialistSeparator
from stemgenrt.banded import BandSeparator


@pytest.fixture(scope="module")
def system():
    with torch.random.fork_rng(devices=[]),torch.no_grad():
        torch.manual_seed(953)
        peers = {k:SpecialistSeparator(source=k).eval() for k in ("drums","bass")}
        peers["vocals"] = BandSeparator().eval()
        for m in peers.values():m.requires_grad_(False)
        head = live.base.StemAttentionRemix("joint")
        head.layers[-1].weight.normal_(std=.1)
        head.projection[-1].weight.normal_(std=.01)
        return peers,head.eval().requires_grad_(False)


def audio(b,hops):
    return .07*torch.randn((b,2,hops*128),generator=torch.Generator().manual_seed(1586))


@pytest.mark.parametrize("arm",screen.ARMS)
@pytest.mark.parametrize("hops",[1,3,16])
@pytest.mark.parametrize("batch",[1,2])
@torch.no_grad()
def test_identical_start_and_live_output(system,arm,hops,batch):
    peers,base = system
    net = screen.initial_head(base,arm)
    x = audio(batch,16+hops)
    rows = screen.context(peers,x,16*128,lambda:None)
    start = screen.refine(rows,base,"start")
    result = screen.refine(rows,net,arm)
    assert torch.equal(result,start)
    weights = screen.recurrent(peers) if arm=="joint" else None
    graph = screen.live_model(peers,arm,net,weights)
    assert graph.algorithmic_latency_samples==255 and graph.graph_alignment_samples==127
    assert graph.peers["drums"] is not peers["drums"]
    torch.testing.assert_close(graph.separate(x,block=128)[...,16*128:],result,
                               rtol=2.e-4,atol=2.e-5)
    torch.testing.assert_close(result.sum(1),x[...,16*128:],rtol=2.e-5,atol=2.e-6)


@pytest.mark.parametrize("arm",screen.ARMS)
def test_exact_contract(arm):
    spec = screen.specification(arm)
    assert spec["adapted_grus"]==(12 if arm=="joint" else 0)
    assert spec["extra_live_parameters"]==0
    assert spec["live"]["route_shift_bands"]==(16 if arm=="rotated" else 0)
    assert spec["live"]["algorithmic_latency_samples"]*10000<=58*44100
    assert spec["live"]["sample_rate"]==44100 and spec["live"]["hop_samples"]==128


@pytest.mark.parametrize("start",[0,127,128,7*128,1025,4096,True,1024.])
def test_context_rejects_bad_alignment(system,start):
    with pytest.raises(ValueError):screen.context(system[0],audio(1,32),start,lambda:None)


@pytest.mark.parametrize("arm",screen.ARMS)
def test_private_gradients_and_global_null(system,arm):
    peers,base = system
    work = copy.deepcopy(peers)
    gates = screen.recurrent(work)
    if arm=="joint":gates.requires_grad_(True).train()
    net = screen.initial_head(base,arm)
    rows = screen.context(work,audio(2,31),1280,lambda:None)
    y = screen.refine(rows,net,arm)
    params = list(net.parameters())+list(gates.parameters() if arm=="joint" else [])
    grad = torch.autograd.grad((y*torch.randn_like(y)).sum(),params)
    inactive = {id(x) for x in net.local.parameters()} if arm=="global" else set()
    for p,g in zip(params,grad,strict=True):
        assert torch.isfinite(g).all()
        if id(p) in inactive:assert not g.any()
    assert all(g.abs().sum()>0 for p,g in zip(params,grad,strict=True)
               if id(p) in {id(t) for t in gates.parameters()})
    for key in live.SOURCES:
        assert not any(t.requires_grad for t in peers[key].parameters())
    stream.verify(peers)


@pytest.mark.parametrize("arm",screen.ARMS)
def test_deployment_never_swallows_wrong_worker_set(system,arm):
    peers,base = system
    head = screen.initial_head(base,arm)
    bad = None if arm=="joint" else screen.recurrent(peers)
    with pytest.raises(ValueError):screen.live_model(peers,arm,head,bad)


@torch.no_grad()
def test_changed_gates_survive_single_hop_calls(system):
    peers,base = system
    new = copy.deepcopy(screen.recurrent(peers))
    for layer in new.parameters():layer.add_(.001)
    head = screen.initial_head(base,"joint")
    for layer in head.local:layer.weight.normal_(std=.02)
    model = screen.live_model(peers,"joint",head,new)
    for a,b,c in zip(screen.recurrent(peers).parameters(),new.parameters(),
                       screen.recurrent(model.peers).parameters(),strict=True):
        assert torch.equal(b,c) and not torch.equal(a,c)
    x = audio(1,29)
    y = screen.refine(screen.context(model.peers,x,1024,lambda:None),head,"joint")
    torch.testing.assert_close(model.separate(x,block=128)[...,1024:],y,rtol=2.e-4,atol=2.e-5)
    with pytest.raises(ValueError):screen.check_branch("global",head)


def test_bad_arm():
    for k in ("strict","bands","unknown",None):
        with pytest.raises(ValueError):screen.specification(k)


def test_amplitude_preserves_small_values_and_zero_subgradient():
    from stemgenrt.hop_spectrum import _amplitude
    x = torch.tensor([0.,1.e-26,1.e-8,.001,.5,1.,2.],requires_grad=True)
    y = _amplitude(x)
    assert torch.equal(y,x.detach().sqrt())
    g, = torch.autograd.grad(y.sum(),x)
    assert g[0]==0 and torch.isfinite(g).all()
    torch.testing.assert_close(g[1:],.5/y[1:])


@pytest.mark.parametrize("region",["silence","cut","isolated","empty_band"])
def test_no_singular_amplitude_gradient(region):
    from stemgenrt import hop_spectrum as bank
    z = torch.randn((1,5,256,4,2,2),generator=torch.Generator().manual_seed(843))
    if region=="silence":z.zero_()
    if region=="cut":z[:,2:].zero_()
    if region=="isolated":z[:,:,:,1:].zero_()
    if region=="empty_band":z[:,:,7].zero_()
    z.requires_grad_(True)
    def observe(x):
        return bank.analyze(x,bank.coordinates(),torch.tensor(bank.PAIRS))
    features,gate = observe(z)
    expected = observe(z.detach())
    assert torch.equal(features,expected[0]) and torch.equal(gate,expected[1])
    g, = torch.autograd.grad(features.sum()+gate.sum(),z)
    assert torch.isfinite(g).all()
    if region=="silence":assert not g.any()


@pytest.mark.parametrize("case",["silence","cut"])
def test_workers_receive_finite_gradients_through_silence(system,case):
    peers,base = system
    shadow = copy.deepcopy(peers)
    gates = screen.recurrent(shadow).requires_grad_(True).train()
    head = screen.initial_head(base,"joint")
    x = audio(2,43)
    if case=="silence":x[0].zero_()
    else:x[0,:,19*128-3:].zero_()
    rows = screen.context(shadow,x,1280,lambda:None)
    y = screen.refine(rows,head,"joint")
    adjoint = audio(8,33).reshape_as(y)
    grads = torch.autograd.grad((y*adjoint).sum(),list(gates.parameters()))
    assert len(grads)==48 and all(torch.isfinite(g).all() for g in grads)
    assert all(g.abs().sum()>0 for g in grads)


@pytest.mark.parametrize("old,new",[(0.,0.),(0.,.01),(.01,0.),(.01,.1),(.01,1.e-15),(1.e-15,.02)])
def test_preview_derivative_at_silence(old,new):
    from stemgenrt.preview_remix import cap_preview
    x = torch.full((1,2,4,2,128),old,requires_grad=True)
    y = torch.full_like(x,new,requires_grad=True)
    z = cap_preview(x,y)
    a,b = (t.detach().square().sum((-1,-2,-3),keepdim=True) for t in (x,y))
    expected = y.detach()*(a/b.clamp_min(1.e-12)).sqrt().clamp_max(1.)
    assert torch.equal(expected,z)
    assert all(torch.isfinite(t).all() for t in torch.autograd.grad(z.sum(),(x,y)))
