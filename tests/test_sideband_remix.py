"""Synthetic checks for an independent, finite-history transfer on prepared file estimates."""
import math

import pytest
import torch

from stemgenrt import sideband_remix as m, sideband_basis as fine, window_remix as short
from stemgenrt import sideband_remix_evaluation as play


def signal(length,batch=1,seed=719):
    generator = torch.Generator().manual_seed(seed)
    dry,d,b,v = torch.randn((4,batch,2,length),generator=generator)*.05
    return dry,torch.stack([d,b,v,dry-((d+b)+v)],dim=1)


def make(arm,active=True):
    with torch.random.fork_rng(devices=[]),torch.no_grad():
        torch.manual_seed(771)
        net = m.SidebandRemix(arm).eval().requires_grad_(False)
        if active:
            net.layers[-1].weight.normal_(std=.07)
            net.low[-1].weight.normal_(std=.07)
        return net


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("n",[1,2,3,4,5,6,7,8,11,23])
def test_zero_and_restart(arm,n):
    x,stems = signal(n*m.STEP,batch=2)
    net = make(arm,False)
    spec = m.inspect_adapter(net,arm)
    assert spec["parameters"]==22512 and spec["added_dense_macs_per_hop"]==785056
    assert spec["group_one_required_samples"]==3712 and spec["alignment_samples"]==3072
    assert not spec["live_input"] and spec["file_playback"]
    y,states = play.aligned(net,x,stems,group=2)
    assert torch.equal(y,stems)
    assert [list(t.shape) for t in states]==[[2,*s] for s in m.SHAPES]
    assert sum(t.numel() for t in states)==2*spec["additional_state_floats"]==276434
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


@pytest.mark.parametrize("key",["window","pairs","coordinates","basis","lag","offset","bias","empty","bad_arm"])
def test_model_integrity(key):
    net = make("joint")
    if key in ("window","pairs","coordinates","basis","lag","offset"):
        getattr(net,key).flatten()[1] += 1
    elif key=="bias":
        net.layers[1].bias[4] = math.nan
    elif key=="empty":
        net.layers.pop(-1)
    elif key=="bad_arm":
        net.arm = "local"
    with pytest.raises(ValueError):
        m.inspect_adapter(net,"joint")


@pytest.mark.parametrize("key",range(15))
def test_invalid_interface(key):
    net = make("local")
    x,z = signal(m.STEP)
    state = list(net.initial(1))
    if key==13:
        state[-1] = state[-1].double()
    elif key==14:
        state[4] = state[4].half()
    elif key<6:
        state[key] = state[key][...,:-1]
    elif key==6:
        state.pop()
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
@pytest.mark.parametrize("n",[1,2,3,8,19,27,42])
def test_basis_integrity(arm,n):
    net = make(arm)
    gen = torch.Generator().manual_seed(139)
    z = torch.randn((2,n,11,4,2,2),generator=gen)
    old = torch.randn((2,*fine.SHAPE),generator=gen)
    bands,shift,tail = fine.split(z,old,net.basis,net.lag,arm)
    ref = torch.cat((old,z[:,:,1:]),1)
    center = ref[:,16:16+n]
    torch.testing.assert_close(bands.sum(3),center,atol=2.e-6,rtol=1.e-6)
    assert torch.equal(tail,ref[:,n:])
    assert float(shift.abs().max())<=.5
    if arm=="local":
        assert not shift.count_nonzero()
    history = ref[:,4:].unfold(1,16,1)
    if arm=="short":
        history = history[...,9:]
    target = history.double().square().sum((-1,-2))/16
    torch.testing.assert_close(bands.double().square().sum((-1,3)),target,atol=3.e-6,rtol=2.e-6)


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("drift",[-.49,-.33,-.25,0.,.17,.25,.49])
def test_nearby_tones(arm,drift):
    """Two independent complex tones in the same carrier separated by 5.383 Hz."""
    net = make(arm)
    z = torch.zeros((1,20,11,4,2,2))
    t = torch.arange(-16,4,dtype=torch.float64)
    idx = torch.arange(1,11,dtype=torch.float64)
    for i in range(2):
        angle = 2*math.pi*(idx/4+(i+drift)/16)[:,None]*t
        z[0,:,1:,i] = torch.stack((angle.cos(),angle.sin()),-1).transpose(0,1).unsqueeze(-2)
    result,shift,_ = fine.split(z,torch.zeros(1,*fine.SHAPE),net.basis,net.lag,arm)
    offset = torch.zeros(10) if arm=="local" else torch.full((10,),drift)
    torch.testing.assert_close(shift[0,-1],offset,rtol=0.,atol=.0017)
    for i in range(2):
        energy = result[0,-1,:,:,i,0].square().sum(-1)
        fraction = energy[:,8+i]/energy.sum(1)
        if arm=="joint":
            assert float(fraction.min())>.99998
        if arm=="short":
            torch.testing.assert_close(fraction,torch.full_like(fraction,7./16.),atol=2.e-5,rtol=0.)
        if arm=="local" and abs(drift)>.47:
            assert float(fraction.max())<.44


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("n",[1,3,8,21,43])
def test_no_change_in_rhythm_sum(arm,n):
    net = make(arm)
    x,z = signal(m.STEP*n)
    combined,_ = play.aligned(net,x,z)
    net.low[-1].weight.zero_()
    basic,_ = play.aligned(net,x,z)
    diff = combined-basic
    assert float(diff[:,0].abs().max())>1.e-6
    assert float((diff[:,0]+diff[:,1]).abs().max())<3.e-7
    assert torch.equal(combined[:,2],basic[:,2])
    assert float(diff[:,3].abs().max())<3.e-7
    ref = short.WindowRemix("joint").eval().requires_grad_(False)
    ref.layers.load_state_dict(net.layers.state_dict())
    y,_ = play.aligned(ref,x,z)
    assert torch.equal(y,basic)


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("case",["zero","same","opposed","quarter","mixed"])
def test_lag_angle(arm,case):
    x = torch.zeros(2,20,10,4,2,2)
    d = dict(zero=(0.,0.),same=(1.,0.),opposed=(-1.,0.),quarter=(0.,1.),mixed=(0.,-1.))
    if case!="zero":
        x[:,:4,...,0] = 1.
        x[:,-4:] = torch.tensor(d[case])
    shift = fine.frequency(x,arm)
    assert shift.shape==(2,1,10)
    target = dict(zero=0.,same=0.,opposed=.5,quarter=.25,mixed=-.25)[case]
    expected = 0. if arm=="local" else target
    torch.testing.assert_close(shift,torch.full_like(shift,expected),atol=.0017,rtol=0.)


@pytest.mark.parametrize("source",range(4))
@pytest.mark.parametrize("angle",[0.,math.pi/2,math.pi])
def test_transfer_is_opposed(source,angle):
    sub = torch.zeros(1,1,10,16,4,2,2)
    sub[0,0,2,4,source] = torch.tensor([[.2,-.4],[-.3,.6]])
    w = torch.zeros(1,1,10,16,4,2)
    w[0,0,2,4,source] = torch.tensor([math.cos(angle),math.sin(angle)])
    change = fine.move(sub,w.flatten(-2),torch.ones(1,1,10,1,1),torch.ones(1,1,3))
    output = fine.add(torch.zeros(1,1,3,2,1024,2),change)
    value = torch.view_as_complex(sub[0,0,2,4,source])*complex(math.cos(angle),math.sin(angle))
    torch.testing.assert_close(output[0,0,0,:,3],torch.view_as_real(value))
    assert torch.equal(output[:,:,1],-output[:,:,0])
    assert not output[:,:,2].count_nonzero()
    assert not output[:,:,:,:,:3].count_nonzero()
    assert not output[:,:,:,:,4:].count_nonzero()
