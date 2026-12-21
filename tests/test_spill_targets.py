"""The training labels can use future references. Predictions must never see them."""
import math

import pytest
import torch

from stemgenrt import spill_targets as q, spill_remix as m, spill_remix_data as data
from stemgenrt import specialist_exchange_stream as stream
from stemgenrt.specialist_exchange_training import SupervisedPrediction


def clips(batch=2,n=5,scale=.1):
    generator = torch.Generator().manual_seed(812)
    x = torch.randn(batch,2,128*n,generator=generator)*scale
    parts = torch.randn(batch,3,2,128*n,generator=generator)*scale*.4
    truth = parts+torch.randn(parts.shape,generator=generator)*scale*.25
    return stream.combine(x,parts.unbind(1)),stream.combine(x,truth.unbind(1)),x


def direct(y,t,x,hop,a,b):
    """Independent indexing and FP64 arithmetic on one filter's complete support."""
    y,t,x = [z.double() for z in (y,t,x)]
    start = 128*hop
    stop = start+256
    w = torch.tensor([.5-.5*math.cos(math.pi*i/127) for i in range(128)],dtype=torch.double)
    weight = torch.cat((w,1-w))
    ref = (x[:,start:stop].square().mean(0)*weight).sum()
    results = []
    for dest in sorted((a,b)):
        for source in [min(a,b),max(a,b),3]:
            for sign in (1.,-1.):
                d = t[dest,:,start:stop]-y[dest,:,start:stop]
                residual = (d[0]+sign*d[1])/2
                for lag in (0,32):
                    part = y[source,:,start-lag:stop-lag]
                    donor = (part[0]+sign*part[1])/2
                    num = 2*torch.dot(weight,residual*donor)
                    denom = torch.dot(weight,residual.square()+donor.square())+.001*ref+128.e-12
                    results.append(float(num/denom))
    return torch.tensor(results)


@pytest.mark.parametrize("scale",[0.,1.e-7,.001,1.,4.])
@pytest.mark.parametrize("n",[3,4,9])
def test_references_against_independent_calculation(scale,n):
    y,t,x = clips(2,n,scale)
    v = q.labels(y,t,x)
    assert v.shape==(2,n-2,3,2,24)
    assert v.abs().max()<=1 and not v.requires_grad
    for i in range(3):
        for k,other in enumerate([(i-1)%3,(i+1)%3]):
            assert torch.equal(v[:,:,i,k],v[:,:,other,1-k])
            for j in sorted({1,n-2}):
                expected = direct(y[1],t[1],x[1],j,i,other)
                torch.testing.assert_close(v[1,j-1,i,k],expected,rtol=5.e-6,atol=5.e-7)


@pytest.mark.parametrize("speaker",range(3))
@pytest.mark.parametrize("channel",range(2))
@pytest.mark.parametrize("recipient",range(2))
@pytest.mark.parametrize("donor",range(3))
@pytest.mark.parametrize("mode",[0,1])
@pytest.mark.parametrize("lag",[0,32])
def test_signed_alignment(speaker,channel,recipient,donor,mode,lag):
    pair = sorted([speaker,(speaker+2-channel)%3])
    src,role = (pair+[3])[donor],pair[recipient]
    y = torch.zeros(1,4,2,512)
    s = torch.tensor([1.,1.-2*mode])
    y[0,src,:,255-lag]=s
    t = y.clone()
    t[0,role,:,255]-=s
    x = y.sum(dim=1)
    label = q.labels(y,t,x)
    score = label[0,0,speaker,channel].reshape(2,3,2,2)
    assert score[recipient,donor,mode,lag//32]<-.99
    assert torch.count_nonzero(score)==1
    assert torch.equal(q.labels(-y,-t,-x),label)
    assert torch.equal(q.labels(y,2*y-t,x),-label)


@pytest.mark.parametrize("offset",[0,95,96,128,129,170,255,256,300,383,384,510,600])
def test_complete_label_support_and_delayed_boundary(offset):
    y,t,x = clips(1,5)
    base = q.labels(y,t,x)[:,0]
    u = t.clone()
    u[:,0,:,offset]+=.1
    assert torch.equal(q.labels(y,u,x)[:,0],base)==(not 129<=offset<=382)
    v = y.clone()
    v[:,3,:,offset]+=.1
    assert torch.equal(q.labels(v,t,x)[:,0],base)==(not 97<=offset<=382)


@pytest.mark.parametrize("n",[3,8,31])
def test_labels_with_block_overlap(n):
    y,t,x = clips(1,n+5)
    whole = q.labels(y,t,x)
    left = q.labels(*(p[...,:n*128] for p in (y,t,x)))
    right = q.labels(*(p[...,(n-2)*128:] for p in (y,t,x)))
    torch.testing.assert_close(whole,torch.cat((left,right),dim=1))


@pytest.mark.parametrize("mode",["short","empty","partial","grad","double","mono","stem","batch","rank","dry"])
def test_reject_changed_geometry(mode):
    y,t,x = clips()
    if mode=="short":y,t,x = clips(n=2)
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
def test_report_weighting_by_training_role(arm,index):
    y,t,x = clips(4,16)
    prepared = q.targets(y,t,x)
    ref = prepared[1]
    report = ref.clone()
    report[index]+=.25
    prediction = SupervisedPrediction(y,report)
    old = q.audio.objective(y,prepared[0])
    total,ordinary,control = q.objective(prediction,prepared,arm)
    penalty = 0. if arm=="latent" else .25**2
    torch.testing.assert_close(ordinary,old[1]+(0. if index%2 else penalty))
    torch.testing.assert_close(control,old[2]+(penalty if index%2 else 0.))
    torch.testing.assert_close(total,.8*ordinary+.2*control)
    if arm=="latent":
        assert torch.equal(total,old[0])


@pytest.mark.parametrize("arm",m.ARMS)
@pytest.mark.parametrize("initial",[False,True])
def test_gradient_paths_without_optimizer(arm,initial):
    y,t,x = clips(4,17)
    generator = torch.Generator().manual_seed(709)
    bands = tuple(torch.randn(4,17,n,d,generator=generator)
                  for n,d in zip(m.link.BANDS,m.link.WIDTHS,strict=True))
    net = m.SpillRemix(arm)
    if not initial:
        with torch.no_grad():
            for layer in net.filters:
                layer.weight.normal_(std=.01,generator=generator)
    rows = (*bands,y,x,x[...,128:],t[...,128:])
    prediction = data.predict(None,rows,net)
    base = data.predict(None,rows)
    assert torch.equal(base,prediction.waveform)==initial
    targets = q.targets(base,rows[-1],rows[-2])
    value,_,_ = q.objective(prediction,targets,arm)
    params = list(net.parameters())
    grads = torch.autograd.grad(value,params)
    assert len(grads)==len(params)==30
    assert all(torch.isfinite(u).all() for u in grads)
    for (name,p),g in zip(net.named_parameters(),grads,strict=True):
        if name.startswith("speak."):
            assert bool(g.any())==((not initial) or arm!="latent")
        if name.startswith("filters."):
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
def test_score_boundaries_and_energy_totals(start,chunk):
    from stemgenrt.spill_remix_evaluation import report_errors
    y,t,x = clips(1,18)
    targets = q.labels(y[...,start:],t[...,start:],x[...,start:])
    z = torch.full((1,19,3,2,24),.5)
    z[:,start//128+2:-1] = targets
    test = {"local":-z,"joint":z,"latent":z*0.}
    pieces = {k:a.split(chunk,dim=1) for k,a in test.items()}
    result = report_errors(y,t,x,start,pieces)
    assert result["hops"]==16-start//128
    assert len(result["target"])==6
    assert result["arms"]["joint"]["error"]==[0.]*6
    for k,row in result["arms"].items():
        for i,power in enumerate(result["target"]):
            direct_power = float(targets[:,:,i//2,i%2].double().square().sum())
            assert power==pytest.approx(direct_power)
            assert row["predicted"][i]==pytest.approx(power*int(k!="latent"))
            assert row["error"][i]==pytest.approx(power*{"local":4,"joint":0,"latent":1}[k])


@pytest.mark.parametrize("kind",["left","right","arm","shape","nan","bound","sample","batch"])
def test_invalid_measurement_edges(kind):
    from stemgenrt.spill_remix_evaluation import report_errors
    y,t,x = clips(1,9)
    z = torch.zeros(1,10,3,2,24)
    a = {k:[z] for k in m.ARMS}
    start = 0
    if kind=="left":start=-128
    if kind=="right":start=128*7
    if kind=="arm":a.pop("local")
    if kind=="shape":a["joint"] = [z[:,1:]]
    if kind=="nan":z[0,3,1,1,1]=float("nan")
    if kind=="bound":z[0,3,2,0,0]=1.1
    if kind=="sample":start=1
    if kind=="batch":y,t,x = clips(2,9)
    with pytest.raises((ValueError,ArithmeticError)):
        report_errors(y,t,x,start,a)
