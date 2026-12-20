"""Synthetic checks for an independent, finite-history transfer on prepared file estimates."""
import math

import pytest
import torch

from stemgenrt import window_remix as m, window_spectrum as grid
from stemgenrt import window_remix_evaluation as play


def signal(length,batch=1,seed=719):
    generator = torch.Generator().manual_seed(seed)
    dry,d,b,v = torch.randn((4,batch,2,length),generator=generator)*.05
    return dry,torch.stack([d,b,v,dry-((d+b)+v)],dim=1)


def make(arm,active=True):
    with torch.random.fork_rng(devices=[]),torch.no_grad():
        torch.manual_seed(771)
        net = m.WindowRemix(arm).eval().requires_grad_(False)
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


@pytest.mark.parametrize("key",["window","pairs","coordinates","bias","empty","bad_arm"])
def test_model_integrity(key):
    net = make("joint")
    if key in ("window","pairs","coordinates"):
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

@pytest.mark.parametrize("slot",[0,1,30,31,32,33,63,64,65,95,96,127])
def test_bin_coverage(slot):
    x = torch.zeros(1,2,128,2)
    x[:,:,slot] = torch.tensor([.5,-2.])
    y = grid.spread(x)
    assert y.shape==(1,2,1024,2)
    assert y[0,0,:,0].count_nonzero()==grid.WIDTHS[slot//32]
    assert torch.equal(grid.group(y),x)


@pytest.mark.parametrize("pair",range(6))
@pytest.mark.parametrize("angle",[0.,math.pi/2,math.pi])
def test_phase_is_available_only_in_full_features(pair,angle):
    z = torch.zeros(1,1,1024,4,2,2)
    i,j = (r[pair] for r in grid.PAIRS)
    z[:,:,:,i,:,0] = 1.
    z[:,:,:,j,:,0] = math.cos(angle)
    z[:,:,:,j,:,1] = math.sin(angle)
    api = (grid.coordinates(),torch.tensor(grid.PAIRS))
    raw,gate = grid.analyze(z,*api,True)
    limited,control = grid.analyze(z,*api,False)
    assert raw.shape==(1,1,128,32) and torch.equal(gate,control)
    assert not limited[...,8:24].count_nonzero()
    assert torch.equal(raw[...,:8],limited[...,:8])
    assert torch.equal(raw[...,24:],limited[...,24:])
    assert abs(float(raw[0,0,0,12+pair])-math.cos(angle))<.001
    assert abs(float(raw[0,0,0,18+pair])+math.sin(angle))<.001


@pytest.mark.parametrize("source",range(4))
@pytest.mark.parametrize("destination",range(3))
@pytest.mark.parametrize("imag",[False,True])
def test_one_matrix_entry(source,destination,imag):
    generator = torch.Generator().manual_seed(104)
    z = torch.randn((1,2,1024,4,2,2),generator=generator)
    w = torch.zeros(1,2,128,3,4,2)
    w[:,:,:,destination,source,int(imag)] = .25
    out = grid.transfer(z,w.flatten(3),torch.ones(1,2,3))
    expected = torch.zeros_like(out)
    a = torch.view_as_complex(z.contiguous())[:,:,:,source]
    value = a*(.25j if imag else .25)
    expected[:,:,destination] = torch.view_as_real(value.transpose(2,3))
    assert torch.equal(out,expected)


@pytest.mark.parametrize("n",[1,2,3,4,8,9,15,20])
def test_quarters_are_added_in_order(n):
    rng = torch.Generator().manual_seed(4)
    frames = torch.randn(2,n,3,2,2048,generator=rng)
    direct = torch.zeros(2,3,2,(3+n)*512)
    for j in range(n):
        direct[...,512*j:512*j+2048] += frames[:,j]
    state = torch.zeros(2,3,2,3072)
    out,c = grid.synthesize(frames,state)
    flush,_ = grid.synthesize(torch.zeros(2,3,3,2,2048),c)
    torch.testing.assert_close(torch.cat([out,flush],-1),direct,atol=1.e-6,rtol=1.e-5)


def test_unit_gain_taper():
    window = m.constants()["window"]
    total = window.reshape(4,-1).square().sum(0)
    torch.testing.assert_close(total,torch.full_like(total,1.5),rtol=1.e-6,atol=1.e-6)
