"""Independent checks for allocation, error targets, supervision and diagnostic readings."""
import math

import pytest
import torch

from stemgenrt import allocation_targets as q, allocation_remix as m, allocation_remix_data as data
from stemgenrt import specialist_exchange_stream as stream
from stemgenrt.specialist_exchange_training import SupervisedPrediction


def clips(batch=2,n=5,scale=.1):
    generator = torch.Generator().manual_seed(812)
    x = torch.randn(batch,2,128*n,generator=generator)*scale
    parts = torch.randn(batch,3,2,128*n,generator=generator)*scale*.4
    truth = parts+torch.randn(parts.shape,generator=generator)*scale*.25
    return stream.combine(x,parts.unbind(1)),stream.combine(x,truth.unbind(1)),x


@pytest.mark.parametrize("mask",range(16))
@pytest.mark.parametrize("equal",[False,True])
@pytest.mark.parametrize("rescale",[1.,1.e-12,1.e-28])
def test_projection_is_weighted_least_squares(mask,equal,rescale):
    g = torch.Generator().manual_seed(46)
    x = torch.rand(2,3,2,4,36,generator=g,dtype=torch.double)*2.-1.
    scale = torch.tensor([.7 if (mask>>i)&1 else 0. for i in range(4)],dtype=x.dtype)
    gate = scale[None,None].expand(2,3,4)*rescale
    p = torch.rand(2,3,2,4,generator=g,dtype=x.dtype)+.05
    p = p/p.sum(-1,keepdim=True)
    z = m.allocate(x,gate,p,equal=equal)
    assert z.isfinite().all() and z.abs().max()<=3.*rescale
    torch.testing.assert_close(z.sum(3),torch.zeros_like(z[:,:,:,0]),atol=rescale*1.e-14,rtol=0.)
    active = scale>0
    assert not z[:,:,:,~active].any()
    if not active.any():return
    raw = x*gate[:,:,None,:,None]
    weights = gate[:,:,None,:,None]*(torch.ones_like(p) if equal else p).unsqueeze(-1)
    changes = ((z-raw)[:,:,:,active]/weights[:,:,:,active])
    torch.testing.assert_close(changes,changes[...,0:1,:].expand_as(changes),atol=2.e-13,rtol=0.)
    # A feasible difference between two active rows must increase the weighted cost.
    if active.sum()>=2:
        i,j = active.nonzero().flatten()[:2]
        trial = z.clone()
        trial[:,:,:,i]+=rescale*.01
        trial[:,:,:,j]-=rescale*.01
        def cost(v):
            return ((v-raw).square()[:,:,:,active]/weights[:,:,:,active]).sum(3)
        assert (cost(trial)>cost(z)).all()


@pytest.mark.parametrize("equal",[False,True])
@pytest.mark.parametrize("k",range(4))
def test_permutations_and_single_weights(k,equal):
    rng = torch.Generator().manual_seed(28)
    bank = torch.randn(1,2,2,4,36,generator=rng)
    g = torch.ones(1,2,4)
    p = torch.zeros(1,2,2,4)
    p[...,k]=1
    z = m.allocate(bank,g,p,equal=equal)
    expected = bank-bank.mean(-2,keepdim=True) if equal else bank.clone()
    if not equal:expected[:,:,:,k]-=bank.sum(3)
    torch.testing.assert_close(z,expected)
    order = torch.tensor([3,1,0,2]).roll(k)
    other = m.allocate(bank[:,:,:,order],g[:,:,order],p[:,:,:,order],equal=equal)
    torch.testing.assert_close(other,z[:,:,:,order])


@pytest.mark.parametrize("scale",[0.,1.e-7,.01,.4,5.])
@pytest.mark.parametrize("frames",[2,3,8])
def test_exact_error_shares(scale,frames):
    y,t,x = clips(2,frames,scale)
    labels = q.labels(y,t,x)
    assert labels.shape==(2,frames-1,2,4)
    assert (labels>0.).all()
    torch.testing.assert_close(labels.sum(-1),torch.ones_like(labels[...,0]))
    assert torch.equal(labels,q.labels(-y,-t,-x))
    w = torch.tensor([math.sin(math.pi*j/254)**2 for j in range(128)],dtype=torch.double)
    w = torch.cat((w,1.-w))
    d = t.double()-y.double()
    expect = torch.zeros_like(labels)
    for j in range(frames-1):
        a = slice(j*128,j*128+256)
        ridge = .0001*(x.double()[:,:,a].square().mean(1)*w).sum(-1)+128.e-12
        for u in range(2):
            r = (d[:,:,0,a]+(1-2*u)*d[:,:,1,a])/2.
            score = (w*r.square()).sum(-1)+ridge[:,None]
            expect[:,j,u] = score/score.sum(-1,keepdim=True)
    torch.testing.assert_close(labels,expect,rtol=2.e-6,atol=2.e-7)


@pytest.mark.parametrize("source",range(4))
@pytest.mark.parametrize("mode",[0,1])
@pytest.mark.parametrize("sample",[0,1,127,128,254,255])
def test_coefficient_support(source,mode,sample):
    y,t,x = clips(1,3,0.)
    t[0,source,:,sample] = torch.tensor([1.,1.-2*mode])
    target = q.labels(y,t,x)
    assert torch.equal(target[0,0,1-mode],torch.full((4,),.25))
    if sample in (0,255):assert (target[0,0,mode]==.25).all()
    else:assert target[0,0,mode,source]>.99


@pytest.mark.parametrize("k",[2,4,12])
def test_labels_under_chunking(k):
    y,t,x = clips(1,k+4)
    whole = q.labels(y,t,x)
    left = q.labels(*(p[...,:k*128] for p in (y,t,x)))
    right = q.labels(*(p[...,(k-1)*128:] for p in (y,t,x)))
    torch.testing.assert_close(whole,torch.cat((left,right),dim=1))


@pytest.mark.parametrize("mode",["short","empty","partial","grad","double","mono","stem","batch","rank","dry"])
def test_reject_changed_geometry(mode):
    y,t,x = clips()
    if mode=="short":y,t,x = clips(n=1)
    if mode=="empty":y,t,x = (u[:0] for u in (y,t,x))
    if mode=="partial":y,t,x = (u[...,:-1] for u in (y,t,x))
    if mode=="grad":t.requires_grad_(True)
    if mode=="double":x = x.double()
    if mode=="mono":x = x[:,:1]
    if mode=="stem":y = y[:,:3]
    if mode=="batch":y = y[:1]
    if mode=="rank":y = y[0]
    if mode=="dry":x = t
    with pytest.raises(ValueError):
        q.labels(y,t,x)


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("index",range(4))
def test_projection_error_weights(arm,index):
    y,t,x = clips(4,16)
    prepared = q.targets(y,t,x)
    pred = prepared[1].clone()
    pred[index] = pred[index].roll(1,dims=-1)
    raw = SupervisedPrediction(y,pred)
    old = q.audio.objective(y,prepared[0])
    total,natural,control = q.objective(raw,prepared,arm)
    expected = .25*(pred[index]-prepared[1][index]).square().sum(-1).mean()
    torch.testing.assert_close(natural,old[1]+(0 if index%2 else expected))
    torch.testing.assert_close(control,old[2]+(expected if index%2 else 0))
    torch.testing.assert_close(total,.8*natural+.2*control)


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("initial",[False,True])
def test_gradient_paths_without_optimizer(arm,initial):
    y,t,x = clips(4,17)
    generator = torch.Generator().manual_seed(709)
    bands = tuple(torch.randn(4,17,n,d,generator=generator)
                  for n,d in zip(m.link.BANDS,m.link.WIDTHS,strict=True))
    net = m.AllocationRemix(arm)
    if not initial:
        with torch.no_grad():
            for layer in (*net.filters,net.other_filter,*net.shares):
                layer.weight.normal_(std=.01,generator=generator)
    rows = (*bands,y,x,x[...,128:],t[...,128:])
    prediction = data.predict(None,rows,net)
    base = data.predict(None,rows)
    assert torch.equal(base,prediction.waveform)==initial
    targets = q.targets(base,rows[-1],rows[-2])
    value,_,_ = q.objective(prediction,targets,arm)
    params = list(net.parameters())
    grads = torch.autograd.grad(value,params)
    assert len(grads)==len(params)==36
    assert all(torch.isfinite(u).all() for u in grads)
    for (name,p),g in zip(net.named_parameters(),grads,strict=True):
        if name.startswith("shares."):
            assert bool(g.any())
        if name.startswith(("filters.","other_filter.")):
            assert g.any()


@pytest.mark.parametrize("fault",["wrong","short","target","dtype","bad_arm","plain","grad"])
def test_reject_bad_auxiliary_input(fault):
    y,t,x = clips(4,16)
    primary,v = q.targets(y,t,x)
    w,arm = v.clone(),"joint"
    if fault=="wrong":w = w.transpose(-2,-3)
    if fault=="short":w = w[:,:-1]
    if fault=="target":v = v[:,:-1]
    if fault=="dtype":v = v.double()
    if fault=="bad_arm":arm = "private"
    if fault=="grad":v.requires_grad_(True)
    pred = y if fault=="plain" else SupervisedPrediction(y,w)
    with pytest.raises(ValueError):
        q.objective(pred,(primary,v),arm)


@pytest.mark.parametrize("start",[0,128,512])
@pytest.mark.parametrize("chunk",[1,5,19])
def test_diagnostic_alignment_and_targets(start,chunk):
    from stemgenrt.allocation_remix_evaluation import split_errors
    y,t,x = clips(1,18)
    targets = q.labels(y[...,start:],t[...,start:],x[...,start:])
    z = torch.full((1,19,2,4),.25)
    z[:,start//128+1:-1] = targets
    test = {"local":z.roll(1,dims=-1),"joint":z,"equal":torch.full_like(z,.25)}
    pieces = {k:a.split(chunk,dim=1) for k,a in test.items()}
    result = split_errors(y,t,x,start,pieces)
    assert result["hops"]==17-start//128 and result["arms"]["joint"]["error"]==[0.,0.]
    assert result["arms"]["joint"]["predicted"]==result["target"]
    assert result["arms"]["equal"]["error"]==result["equal"]
    for i in range(2):
        lhs = targets[0,:,i].double()
        assert result["equal"][i]==pytest.approx(float((lhs-.25).square().sum()))
        assert result["arms"]["local"]["error"][i]==pytest.approx(float((lhs-lhs.roll(1,-1)).square().sum()))


@pytest.mark.parametrize("kind",["left","right","arm","shape","nan","bound","sample","batch","simplex"])
def test_invalid_measurement_edges(kind):
    from stemgenrt.allocation_remix_evaluation import split_errors
    y,t,x = clips(1,9)
    z = torch.full((1,10,2,4),.25)
    a = {k:[z] for k in m.ARMS}
    start = 0
    if kind=="left":start=-128
    if kind=="right":start=128*8
    if kind=="arm":a.pop("local")
    if kind=="shape":a["joint"] = [z[:,1:]]
    if kind=="nan":z[0,3,1,1]=float("nan")
    if kind=="bound":z[0,3,1,0]=1.1
    if kind=="sample":start=1
    if kind=="batch":y,t,x = clips(2,9)
    if kind=="simplex":z[0,0,0,3]=0.
    with pytest.raises((ValueError,ArithmeticError)):
        split_errors(y,t,x,start,a)
