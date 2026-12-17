"""Synthetic checks for an independent, finite-history transfer on prepared file estimates."""
import math

import pytest
import torch

from stemgenrt import axis_remix as m, stem_projection as limit
from stemgenrt import axis_remix_evaluation as play


def signal(length,batch=1,seed=719):
    generator = torch.Generator().manual_seed(seed)
    dry,d,b,v = torch.randn((4,batch,2,length),generator=generator)*.05
    return dry,torch.stack([d,b,v,dry-((d+b)+v)],dim=1)


def make(arm,active=True):
    with torch.random.fork_rng(devices=[]),torch.no_grad():
        torch.manual_seed(771)
        net = m.AxisRemix(arm).eval().requires_grad_(False)
        if active:
            net.layers[-1].weight.normal_(std=.07)
            net.side.weight.normal_(std=.07)
        return net


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("n",[1,2,3,4,5,6,7,8,11,23])
def test_zero_and_restart(arm,n):
    x,stems = signal(n*m.STEP,batch=2)
    net = make(arm,False)
    spec = m.inspect_adapter(net,arm)
    assert spec["parameters"]==20560 and spec["added_dense_macs_per_hop"]==675840
    assert spec["group_one_required_samples"]==3712 and spec["alignment_samples"]==3072
    assert not spec["live_input"] and spec["file_playback"]
    y,states = play.aligned(net,x,stems,group=2)
    assert torch.equal(y,stems)
    assert [list(t.shape) for t in states]==[[2,*s] for s in m.SHAPES]
    assert sum(t.numel() for t in states)==2*spec["additional_state_floats"]==270354
    assert torch.equal(play.aligned(net,x,stems,group=1)[0],stems)


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("block",[1,2,3,4,5,6,7,8,11,16,19,28])
def test_partition_and_replay(arm,block):
    dry,original = signal(21*m.STEP)
    net = make(arm)
    y,final = play.aligned(net,dry,original)
    z,state = play.aligned(net,dry,original,group=block)
    d,b,v,r = z.unbind(1)
    assert torch.equal(r,dry-((d+b)+v))
    assert float((z-original).abs().max())>.0001
    for a,b in zip((y,*final),(z,*state),strict=True):
        torch.testing.assert_close(a,b,rtol=1.e-4,atol=1.e-5)
    x,stems = signal(m.STEP*2,seed=71)
    saved = tuple(v.clone() for v in state)
    u,c = net(x,stems,*state)
    w,k = net(x,stems,*saved)
    assert torch.equal(u,w)
    assert all(torch.equal(a,b) for a,b in zip(c,k,strict=True))
    assert all(torch.equal(a,b) for a,b in zip(state,saved,strict=True))


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("n",[1,3,5,6,7,10,17])
def test_no_future_access_beyond_selected_frames(arm,n):
    """An impulse in a later input may affect exactly the three extra preview slots."""
    length = (n+15)*m.STEP
    net = make(arm)
    dry,original = signal(length)
    changed,estimates = signal(length,seed=17)
    onset = (n+7)*m.STEP
    changed[...,:onset] = dry[...,:onset]
    estimates[...,:onset] = original[...,:onset]
    y,_ = play.aligned(net,dry,original)
    z,_ = play.aligned(net,changed,estimates)
    # The four-window overlap sees three following slots already.
    first = onset-6*m.STEP
    assert torch.equal(y[...,:first],z[...,:first])
    assert float((y-z)[...,first:first+m.STEP].abs().max())>1.e-8


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("batch",[1,2,3])
def test_silence_and_independent_decks(arm,batch):
    net = make(arm)
    dry,original = signal(16*m.STEP,batch=batch)
    dry[0].zero_()
    original[0].zero_()
    y,state = play.aligned(net,dry,original)
    assert not y[0].count_nonzero()
    assert all(t.isfinite().all() for t in state)
    for i in range(batch):
        part,alone = play.aligned(net,dry[i:i+1],original[i:i+1])
        for a,b in zip((y,*state),(part,*alone),strict=True):
            torch.testing.assert_close(a[i:i+1],b,atol=5.e-6,rtol=1.e-4)


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("source",range(4))
def test_one_clean_source_is_fixed(arm,source):
    x,_ = signal(17*m.STEP)
    stems = torch.zeros(1,4,2,x.size(-1))
    stems[:,source] = x
    y,_ = play.aligned(make(arm),x,stems,group=4)
    assert torch.equal(y,stems)


@pytest.mark.parametrize("arm",m.ARMS)
def test_left_right_swap(arm):
    x,a = signal(19*m.STEP)
    net = make(arm)
    y,_ = play.aligned(net,x,a)
    z,_ = play.aligned(net,x.flip(-2),a.flip(-2))
    torch.testing.assert_close(y.flip(-2),z,atol=1.e-6,rtol=1.e-5)


@pytest.mark.parametrize("key",["window","pairs","coordinates","taper","bias","empty","bad_arm"])
def test_model_integrity(key):
    net = make("joint")
    if key in ("window","pairs","coordinates","taper"):
        getattr(net,key).flatten()[1] += 1
    elif key=="bias":
        net.layers[1].bias[4] = math.nan
    elif key=="empty":
        net.layers.pop(-1)
    elif key=="bad_arm":
        net.arm = "local"
    with pytest.raises(ValueError):
        m.inspect_adapter(net,"joint")


@pytest.mark.parametrize("key",range(13))
def test_invalid_interface(key):
    net = make("local")
    x,z = signal(m.STEP)
    state = list(net.initial(1))
    if key<5:
        state[key] = state[key][...,:-1]
    elif key==5:
        state.pop()
    elif key==6:
        state[-1] = state[-1].double()
    elif key==7:
        z = z.double()
    elif key==8:
        z = z[:,:3]
    elif key==9:
        z = z.expand(2,-1,-1,-1)
    elif key==10:
        x = x[:,0]
    elif key==11:
        x,z = signal(m.STEP-1)
    else:
        x,z = signal(0)
    with pytest.raises(ValueError):
        net(x,z,*state)

@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("source",range(3))
@pytest.mark.parametrize("chunk",[1,4,8])
def test_canceling_estimates_do_not_destroy_a_correct_solo(arm,source,chunk):
    x,_ = signal(17*m.STEP)
    estimates = torch.zeros(1,4,2,x.size(-1))
    estimates[:,source] = estimates[:,(source+1)%3] = x
    estimates[:,3] = -x
    assert torch.equal(estimates.sum(1),x)
    y,_ = play.aligned(make(arm),x,estimates,group=chunk)
    assert torch.equal(y[:,source],x)
    assert torch.equal(y[:,(source+1)%3],x)
    assert torch.equal(y,estimates)


def energies(signal):
    blocks = signal.double().unflatten(-1,(-1,m.STEP))
    return blocks.square().sum((2,4))


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("scale",[0.,1.e-6,.002,.2,2.])
@pytest.mark.parametrize("target",[0,1])
def test_realized_block_distances(arm,scale,target):
    dry,stems = signal(11*m.STEP,batch=2)
    p = target*dry[:,None]+scale*stems[:,:3]
    old = torch.cat((p,(dry-((p[:,0]+p[:,1])+p[:,2]))[:,None]),dim=1)
    net = make(arm)
    y,_ = play.aligned(net,dry,old,group=4)
    d,b,v,residual = y.unbind(1)
    assert torch.equal(residual,dry-((d+b)+v))
    anchors = [dry[:,None],0.]
    maximum = 1.
    for j,a in enumerate(anchors):
        lhs = energies(y[:,:3].double()-a)
        rhs = energies(p.double()-a)*(maximum if j else 1.)
        assert torch.all(lhs<=rhs*10.**((limit.ROUND_DB+.0001)/10.))
    for k in (0,m.STEP-1):
        assert torch.equal(y[:,:3,...,k::m.STEP],p[...,k::m.STEP])
    if scale>.01:
        assert (y[:,:3]!=p).any()


@pytest.mark.parametrize("steps",[1,3,8,17])
def test_exact_linked_playback_agreement_with_original_projection(steps):
    from stemgenrt import guarded_remix
    test = make("local")
    parent = guarded_remix.GuardedRemix("joint").eval().requires_grad_(False)
    parent.layers.load_state_dict(test.layers.state_dict(),strict=True)
    x,original = signal(m.STEP*steps)
    a,left = play.aligned(test,x,original,group=4)
    b,right = play.aligned(parent,x,original,group=4)
    assert torch.equal(a,b)
    assert all(torch.equal(y,z) for y,z in zip(left,right,strict=True))


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("fault",["cues","side","weights","bias","taper","width"])
def test_invalid_axis_model(arm,fault):
    net = make(arm)
    if fault=="cues":net.cues = torch.nn.Linear(12,32)
    if fault=="side":net.side = torch.nn.Linear(32,24,bias=False)
    if fault=="weights":net.cues.weight[1,1] = math.inf
    if fault=="bias":net.side.bias[0] = math.nan
    if fault=="taper":net.taper = net.taper.double()
    if fault=="width":net.side = torch.nn.Linear(24,32)
    with pytest.raises(ValueError):
        m.inspect_adapter(net,arm)


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("n",[1,2,5,7,15,18])
@pytest.mark.parametrize("sign",[1.,-1.])
def test_pure_mid_and_side_stay_separate(arm,n,sign):
    x,estimates = signal(m.STEP*n)
    x[:,1] = sign*x[:,0]
    estimates[:,:,1] = sign*estimates[:,:,0]
    y,_ = play.aligned(make(arm),x,estimates,group=2)
    assert torch.equal(y[:,:,1],sign*y[:,:,0])
    assert torch.any(y!=estimates)


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("component",["side","cues"])
def test_controls_gate_only_the_expected_terms(arm,component):
    x,stems = signal(m.STEP*13)
    model = make(arm)
    spec = m.inspect_adapter(model,arm)
    assert spec["offsets"]==list(range(-3,4))
    assert spec["separate_axes"]==(arm!="local")
    assert spec["side_coherence"]==(arm=="joint")
    assert not spec["cross_axis_transfer"] and spec["silence_bound"]
    y,_ = play.aligned(model,x,stems)
    getattr(model,component).weight.zero_()
    z,_ = play.aligned(model,x,stems)
    expected = arm!="local" if component=="side" else arm=="joint"
    assert bool((y-z).abs().max()>1.e-6)==expected
    if not expected:
        assert torch.equal(y,z)
