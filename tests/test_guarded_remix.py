"""Synthetic checks for an independent, finite-history transfer on prepared file estimates."""
import math

import pytest
import torch

from stemgenrt import guarded_remix as m, stem_projection as limit
from stemgenrt import guarded_remix_evaluation as play


def signal(length,batch=1,seed=719):
    generator = torch.Generator().manual_seed(seed)
    dry,d,b,v = torch.randn((4,batch,2,length),generator=generator)*.05
    return dry,torch.stack([d,b,v,dry-((d+b)+v)],dim=1)


def make(arm,active=True):
    with torch.random.fork_rng(devices=[]),torch.no_grad():
        torch.manual_seed(771)
        net = m.GuardedRemix(arm).eval().requires_grad_(False)
        if active:
            net.layers[-1].weight.normal_(std=.07)
        return net


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("n",[1,2,3,4,5,6,7,8,11,23])
def test_zero_and_restart(arm,n):
    x,stems = signal(n*m.STEP,batch=2)
    net = make(arm,False)
    spec = m.inspect_adapter(net,arm)
    assert spec["parameters"]==19384 and spec["added_dense_macs_per_hop"]==638976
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
    first = onset-(3 if arm=="local" else 6)*m.STEP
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
    if arm!="solo":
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
    anchors = [dry[:,None]] if arm=="solo" else [dry[:,None],0.]
    for a in anchors:
        lhs = energies(y[:,:3].double()-a)
        rhs = energies(p.double()-a)
        assert torch.all(lhs<=rhs*10.**((limit.ROUND_DB+.0001)/10.))
    for k in (0,m.STEP-1):
        assert torch.equal(y[:,:3,...,k::m.STEP],p[...,k::m.STEP])
    if scale>.01:
        assert (y[:,:3]!=p).any()


@pytest.mark.parametrize("both",[False,True])
@pytest.mark.parametrize("scale",[1.e-8,.001,1.,100.])
@pytest.mark.parametrize("ratio",[.00001,.2,1.,3.,50.])
def test_projection_preserves_neutral_and_validates_realized_power(both,scale,ratio):
    dry,stems = signal(5*m.STEP,3)
    x = dry*scale
    p = stems[:,:3]*scale
    p[0,0] = x[0]
    p[1,1].zero_()
    q = ratio*stems[:,1:]*scale
    w = limit.taper()
    assert torch.equal(w,w.flip(0)) and w.min()==0. and w.max()==1.
    assert torch.equal(limit.protect(x,p,p,w,both),p)
    y = limit.protect(x,p,q,w,both)
    assert torch.isfinite(y).all()
    assert torch.equal(y[0,0],x[0])
    if both:
        assert not y[1,1].count_nonzero()
    for a in ([x[:,None],0.] if both else [x[:,None]]):
        assert torch.all(energies(y.double()-a)<=1.00118*energies(p.double()-a))
    for t in range(x.size(-1)//m.STEP):
        k = slice(t*m.STEP,(t+1)*m.STEP)
        z = limit.protect(x[...,k],p[...,k],q[...,k],w,both)
        assert torch.equal(z,y[...,k])


@pytest.mark.parametrize("factor",[.05,.2,.95,1.5,2.,8.])
def test_one_and_two_distances_are_different(factor):
    dry,_ = signal(2*m.STEP)
    x = dry[:,None].repeat(1,3,1,1)
    p = torch.zeros_like(x)
    q = x*factor
    w = limit.taper()
    limited = limit.protect(dry,p,q,w,True)
    assert torch.equal(limited,p)
    changed = limit.protect(dry,p,q,w,False)
    assert float(changed.abs().amax())>.001
    torch.testing.assert_close(changed,x*min(2.,factor)*w.repeat(2),atol=1.e-6,rtol=1.e-5)


@pytest.mark.parametrize("problem",["dry","stem","count","weight","switch","length","signal","batch","rank"])
def test_reject_misaligned_constraints(problem):
    dry,stems = signal(3*m.STEP)
    p,q = stems[:,:3],stems[:,1:]
    w,both = limit.taper(),True
    if problem=="dry":dry = dry[:,0]
    if problem=="stem":p = p[:,0:2]
    if problem=="count":q = q[...,:-1]
    if problem=="weight":w = w[1:]
    if problem=="switch":both = 1
    if problem=="length":dry,p,q = [a[...,:-1] for a in (dry,p,q)]
    if problem=="signal":dry = dry.double()
    if problem=="batch":dry,p,q = [a[:0] for a in (dry,p,q)]
    if problem=="rank":p = p[:,0]
    with pytest.raises(ValueError):
        limit.protect(dry,p,q,w,both)
