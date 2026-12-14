"""Analytic controls for paired faders. No model or audio files are used."""
import itertools

import pytest
import torch

from stemgenrt import deck_faders as dj


def synthetic(seed,w=128):
    gen = torch.Generator().manual_seed(seed)
    a = torch.randn(4,2,w,generator=gen)*.25
    # Include a mismatch between the four labels and the physical mixture.
    x = a.sum(0)+torch.randn(2,w,generator=gen)*.02
    estimate = {name:a+torch.randn(a.shape,generator=gen)*size for name,size in (("one",.1),("two",.25))}
    return x,a,estimate


def test_all_pairs_of_complementary_fader_settings():
    subsets = [k for k in itertools.product((0,1),repeat=4) if sum(k) not in (0,4)]
    masks = {tuple(i for i in range(3) if k[i]!=k[3]) for k in subsets}
    assert set(dj.MOVES)==masks and len(masks)==len(subsets)//2==7
    assert dj.NAMES[3]=="drums_bass" and dj.NAMES[-1]=="drums_bass_vocals"


@pytest.mark.parametrize("move",range(7))
@pytest.mark.parametrize("action",["solo","mute","swap"])
def test_single_and_two_deck_arithmetic(action,move):
    a,y,w = synthetic(11)
    b,z,t = synthetic(15)
    err = dj.terms(a,y,w)
    if action=="swap":
        err = dj.swap(err,dj.terms(b,z,t))
    direct,matrix = dj.error_energies(err)
    g = torch.zeros(3,dtype=torch.float64)
    g[list(dj.MOVES[move])] = 1.
    def add(s):
        return s[list(dj.MOVES[move])].double().sum(0)
    def play(v,u):
        if action=="solo":return add(v)
        if action=="mute":return a.double()-add(v)
        return add(v)+b.double()-add(u)
    for k,name in enumerate(w):
        target = (play(w[name],t[name])-play(y,z)).square().sum()
        torch.testing.assert_close(direct[k,move],target,rtol=1.e-12,atol=1.e-12)
        torch.testing.assert_close(g@matrix[k]@g,target,rtol=1.e-12,atol=1.e-12)


@pytest.mark.parametrize("factor",[0.,.1,.75,1.,2.,-1.])
def test_arbitrary_fader_and_cancellation(factor):
    x,y,w = synthetic(12)
    err = dj.terms(x,y,w)
    err[:,0] = -err[:,1]
    direct,matrix = dj.error_energies(err)
    assert torch.equal(direct[:,3],torch.zeros_like(direct[:,3]))
    g = torch.tensor((1.,factor,-.25),dtype=torch.float64)
    for v,q in zip(err,matrix,strict=True):
        actual = v[0]+factor*v[1]-.25*v[2]
        torch.testing.assert_close(g@q@g,actual.square().sum())
    assert dj.swap(err,err).count_nonzero()==0


def test_crop_energy_and_no_cross_deck_normalization_term():
    x,y,w=synthetic(41,8192)
    err=dj.terms(x,y,w)
    err[...,4096:]=0.
    r=dj.summarize(tuple(w),err,[x,-x])
    assert r["first"]["error"]==r["whole"]["error"]
    assert r["whole"]["dry"]==2*float(x.double().square().sum())
    assert r["whole"]["dry"]>r["first"]["dry"]>0.
    assert all(len(row)==7 for row in r["first"]["error"].values())


def test_cross_term_cannot_be_recovered_from_single_energies():
    x=torch.ones(1,3,2,128,dtype=torch.float64)
    pos,p=dj.error_energies(x)
    x[:,0].neg_()
    neg,n=dj.error_energies(x)
    assert torch.equal(pos[:,:3],neg[:,:3])
    assert pos[0,3]==1024. and neg[0,3]==0.
    assert p[0,0,1]==256. and n[0,0,1]==-256.


@pytest.mark.parametrize("fault",["time","count","channel","stems","value","grad","dtype","scalar"])
def test_reject_changed_geometry(fault):
    z=torch.zeros(1,3,2,128,dtype=torch.float64)
    if fault=="time":z=z[...,:0]
    elif fault=="count":z=z[:0]
    elif fault=="channel":z=z[:,:,:1]
    elif fault=="stems":z=z[:,:2]
    elif fault=="value":z[...,0]=float("nan")
    elif fault=="grad":z.requires_grad_()
    elif fault=="dtype":z=z.float()
    else:z=z[0,0,0,0]
    with pytest.raises(ValueError):dj.error_energies(z)


@pytest.mark.parametrize("fault",["input","prediction","shape","truth","time","grad","empty","number"])
def test_reject_bad_track(fault):
    x,y,w=synthetic(35)
    if fault=="input":x=x[:1]
    elif fault=="prediction":w["one"]=w["one"].double()
    elif fault=="shape":w["two"]=w["two"][...,:65]
    elif fault=="truth":y=y[:3]
    elif fault=="time":x=x[:,:0]
    elif fault=="grad":y.requires_grad_()
    elif fault=="empty":w={}
    else:x[0,0]=float("inf")
    with pytest.raises(ValueError):dj.terms(x,y,w)


def test_no_host_measurement(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES","")
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    with pytest.raises(RuntimeError):
        dj.measure_direction(dict(gpu_uuid="none",stop_files=[]),None,None,None)


def test_mismatched_deck_or_summary():
    x,y,w=synthetic(37,5000)
    err=dj.terms(x,y,w)
    with pytest.raises(ValueError):dj.swap(err,err[:1])
    with pytest.raises(ValueError):dj.summarize(["one","one"],err,(x,))
    with pytest.raises(ValueError):dj.summarize(["one"],err,(x,))
    with pytest.raises(ValueError):dj.summarize(tuple(w),err,(x[:,:64],))
    with pytest.raises(ValueError):dj.summarize(tuple(w),err,())


@pytest.mark.parametrize("fault",["none","order","residual","shape","empty","input"])
def test_router_with_exact_synthetic_vectors(monkeypatch,fault):
    # Isolate the routing arithmetic with integer-valued synthetic stereo data.
    # The real public entry point also has a CUDA refusal test above.
    seen = []
    guards = []
    monkeypatch.setattr(dj.data,"require_cuda",lambda p:guards.append(p))
    monkeypatch.setattr(dj.data,"DEVICE",torch.device("cpu"))
    monkeypatch.setattr(dj.data,"SAMPLES",8192)
    monkeypatch.setattr(dj.data,"WARM",128)
    monkeypatch.setattr(dj.data,"LENGTH",8320)
    def deck(sign):
        t = torch.zeros(4,2,8320)
        t[0].fill_(sign)
        return t[0].clone(),t
    def literal(tag,dry,reference):
        seen.append(tag)
        e = reference.clone()
        e[0] += dry.square()
        e[3] = dry-((e[0]+e[1])+e[2])
        if tag=="cut":
            if fault=="order":return dict(shift=e,clean=reference)
            if fault=="residual":e[3] += .01
            if fault=="shape":e=e[:3]
            if fault=="empty":return {}
        return dict(clean=reference,shift=e)
    a,b = deck(1.),deck(-1.)
    if fault=="input":a=(a[0][:,:-1],a[1])
    if fault!="none":
        with pytest.raises((ValueError,ArithmeticError)):
            dj.measure_direction("test",a,b,literal)
        return
    report = dj.measure_direction("test",a,b,literal)
    assert seen==["a","b","fade","cut"] and guards==["test"]*6
    assert tuple(report)==dj.VIEWS
    for r in report.values():
        assert r["whole"]["error"]["clean"]==[0.]*7
    assert report["swap"]["whole"]["error"]["shift"]==[0.]*7
    assert report["cut_pre"]==report["cut_post"]
    assert report["fade_pre"]["whole"]["error"]["shift"][0]>report["fade_post"]["whole"]["error"]["shift"][0]
