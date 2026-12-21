"""Synthetic checks for an independent, finite-history transfer on prepared file estimates."""
import math

import pytest
import torch

from stemgenrt import attention_remix as m, band_attention as attention
from stemgenrt import attention_remix_evaluation as play


def signal(length,batch=1,seed=719):
    generator = torch.Generator().manual_seed(seed)
    dry,d,b,v = torch.randn((4,batch,2,length),generator=generator)*.05
    return dry,torch.stack([d,b,v,dry-((d+b)+v)],dim=1)


def make(arm,active=True):
    with torch.random.fork_rng(devices=[]),torch.no_grad():
        torch.manual_seed(771)
        net = m.AttentionRemix(arm).eval().requires_grad_(False)
        if active:
            net.layers[-1].weight.normal_(std=.07)
        return net


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("n",[1,2,3,4,5,6,7,8,11,23])
def test_zero_and_restart(arm,n):
    x,stems = signal(n*m.STEP,batch=2)
    net = make(arm,False)
    spec = m.inspect_adapter(net,arm)
    assert spec["parameters"]==20920 and spec["added_dense_macs_per_hop"]==786432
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


@pytest.mark.parametrize("arm",m.ARMS)
def test_capacity_and_training_identity(arm):
    model = make(arm)
    spec = m.inspect_adapter(model,arm)
    assert spec["attention_heads"]==2 and spec["head_width"]==6
    assert spec["neighbor_radius"]==(4 if arm=="local" else None)
    assert spec["signal_dependent_routing"]==(arm!="fixed")
    assert spec["offsets"]==[-3,-2,-1,0,1,2,3]
    assert spec["phase_cues"] and spec["added_dense_macs_per_hop"]<=13252672*.06
    assert set(dict(model.named_buffers()))==set(m.constants())
    reference = make("joint").state_dict()
    assert set(model.state_dict())==set(reference)
    assert all(torch.equal(t,reference[k]) for k,t in model.state_dict().items())


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("band",[0,1,4,21,60,66,123,126,127])
def test_single_query_against_explicit_formula(arm,band):
    """Independently compute one row of the two attention matrices in float64."""
    model = make(arm)
    g = torch.Generator().manual_seed(band+421)
    x = torch.randn(2,3,128,32,generator=g)
    output = attention.read(x,model.attention,arm,model.positions,model.nearby)
    row = x[1,2].double()
    data = row/(row.square().mean(-1,keepdim=True)+1.e-4).sqrt()
    address = model.positions.double()
    coords = address/(address.square().mean(-1,keepdim=True)+1.e-4).sqrt()
    argument = coords if arm=="fixed" else data
    query,key,value,project = [layer.weight.double() for layer in model.attention]
    begin,end = (max(0,band-4),min(128,band+5)) if arm=="local" else (0,128)
    heads = []
    for offset in (0,6):
        q = (query@argument[band])[offset:offset+6]
        keys = (argument[begin:end]@key.T)[:,offset:offset+6]
        values = (data[begin:end]@value.T)[:,offset:offset+6]
        scores = keys@q/math.sqrt(6.)
        masses = torch.exp(scores-scores.max())
        heads.append(masses@values/masses.sum())
    expected = row[band]+project@torch.cat(heads)
    torch.testing.assert_close(output[1,2,band].double(),expected,rtol=1.e-5,atol=5.e-7)


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("near,far",[(0,5),(127,3),(1,126),(65,60),(120,85),(30,113)])
def test_remote_value_and_cue_isolation(arm,near,far):
    model = make(arm)
    x = torch.zeros(2,3,128,32)
    before = attention.read(x,model.attention,arm,model.positions,model.nearby)
    assert not before.count_nonzero()
    x[1,2,far,0] = 1.
    after = attention.read(x,model.attention,arm,model.positions,model.nearby)
    assert not after[0].count_nonzero() and not after[1,:2].count_nonzero()
    assert bool(after[1,2,near].count_nonzero())==(arm!="local")
    distance = (torch.arange(128)-far).abs()
    reached = after[1,2].abs().sum(-1)>0.
    assert torch.equal(reached,distance<=(4 if arm=="local" else 127))


@pytest.mark.parametrize("arm",m.ARMS)
def test_only_address_control_ignores_a_changed_query(arm):
    """Change a query while keeping keys and values fixed."""
    model = make(arm)
    q,k,v,p = [layer.weight for layer in model.attention]
    for item in (q,k,v,p):
        item.zero_()
    q[0,0] = k[0,1] = v[0,1] = p[2,0] = 1.
    x = torch.zeros(1,1,128,32)
    x[0,0,1,1] = 1.
    x[0,0,2,0] = -1.
    before = attention.read(x,model.attention,arm,model.positions,model.nearby)
    x[0,0,2,0] = 1.
    after = attention.read(x,model.attention,arm,model.positions,model.nearby)
    difference = after[0,0,2,2]-before[0,0,2,2]
    if arm=="fixed":
        assert difference==0.
    else:
        assert difference>5.5


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("item",["radius","position","head","extra_bias","precision","nonfinite"])
def test_readout_corruption(arm,item):
    model = make(arm)
    if item=="radius":
        model.nearby[0,127] = True
    if item=="position":
        model.positions[1] = model.positions[0]
    if item=="head":
        model.attention.pop(-1)
    if item=="extra_bias":
        model.attention[1] = torch.nn.Linear(32,12)
    if item=="precision":
        model.positions = model.positions.double()
    if item=="nonfinite":
        model.attention[3].weight[0,0] = math.inf
    with pytest.raises(ValueError):
        m.inspect_adapter(model,arm)


@pytest.mark.parametrize("fault",["empty","width","channels","bands","dtype","positions","radius","arm","layers"])
def test_reject_bad_attention_input(fault):
    model = make("fixed")
    x = torch.ones(1,2,128,32)
    if fault=="empty":x = x[:,:0]
    if fault=="width":x = x[...,1:]
    if fault=="channels":x = x[:,0]
    if fault=="bands":x = x[:,:,:127]
    if fault=="dtype":x = x.half()
    if fault=="positions":model.positions = model.positions.T
    if fault=="radius":model.nearby = model.nearby.float()
    if fault=="arm":model.arm = None
    if fault=="layers":model.attention.pop(0)
    with pytest.raises(ValueError):
        attention.read(x,model.attention,model.arm,model.positions,model.nearby)
