"""Analytic controls for a frozen signed backing replay."""
import numpy as np
import pytest

from stemgenrt import balanced_backing as cue


def make(seed,level=.1):
    return (level*np.random.default_rng(seed).normal(size=(2,cue.WIDTH))).astype(np.float32)


def render(x,y):
    d,v = x*.125,x*.25
    return np.stack((d,y,v,x-((d+y)+v)))


def linear(x):
    bias = np.linspace(-.01,.01,cue.WIDTH,dtype=np.float32)
    return render(x,(x*.25+np.roll(x,1,-1)*.125)+bias)


def quadratic(x):
    return render(x,x*x+.001)


def cubic(x):
    return render(x,(x*x)*x)


def run(x,model,d=None,v=None):
    calls = []
    def batch(waves):
        calls.append(len(waves))
        return [model(w) for w in waves]
    back = cue.backgrounds(make(2) if d is None else d,make(3) if v is None else v)
    trials,gain = cue.mixtures(x,back)
    alone = cue.render_set(back,batch)
    mixed = cue.render_set(trials,batch)
    assert calls==[4,3,4,4]
    result,odd = cue.comparisons(trials,mixed,alone,gain)
    assert tuple(result)==cue.SYSTEMS and tuple(odd)==cue.KINDS
    candidate = cue.separate(x,batch)
    assert calls[4:]==[3,3]
    assert candidate.tobytes()==result["half"].tobytes()
    return result,odd


def test_backing_spectrum():
    a,b = cue.synthetic()
    assert a.shape==b.shape==(2,cue.WIDTH)
    assert not a.flags.writeable and not b.flags.writeable
    assert a.tobytes()!=b.tobytes()
    x,y = (np.fft.rfft(z.astype(np.float64)) for z in (a,b))
    for z in (a,b):
        assert np.max(np.abs(z))<=cue.PEAK
        assert abs(np.mean(z.astype(np.float64)**2)-cue.LEVEL**2)<1.e-11
    np.testing.assert_allclose(np.abs(x),np.abs(y),atol=1.e-6)
    np.testing.assert_allclose(x[0]*x[1].conj(),y[0]*y[1].conj(),atol=8.e-6)
    assert np.abs(x[:,np.fft.rfftfreq(cue.WIDTH,1/cue.RATE)<500]).max()<5.e-7
    # The phase control changes temporal structure at matched energy.
    heights = [np.std(v.reshape(2,-1,256).mean(0).var(1)) for v in (a,b)]
    assert heights[0]>5.*heights[1]
    cue.synthetic.cache_clear()
    assert all(u.tobytes()==v.tobytes() for u,v in zip((a,b),cue.synthetic(),strict=True))


@pytest.mark.parametrize("seed",range(4))
@pytest.mark.parametrize("model",[linear,quadratic,cubic])
def test_analytic_response(model,seed):
    x = make(seed)
    results,odd = run(x,model)
    raw = model(x)
    c = cue.synthetic()[0].astype(np.float64)
    for y in results.values():
        assert y[0].tobytes()==raw[0].tobytes()
        assert y[2].tobytes()==raw[2].tobytes()
        assert np.array_equal(y[3],x-((y[0]+y[1])+y[2]))
    if model==linear:
        np.testing.assert_allclose(odd["beat"],0.,atol=3.e-8)
        for k in ("half","full","diffuse","reference"):
            np.testing.assert_allclose(results[k][1],raw[1],atol=4.e-8)
    elif model==quadratic:
        np.testing.assert_allclose(odd["beat"],2.*c*x,atol=6.e-8)
        np.testing.assert_allclose(results["full"][1],raw[1],atol=7.e-8)
        np.testing.assert_allclose(results["uncentred"][1],raw[1]+c*c,atol=7.e-8)
        assert np.max(np.abs(results["uncentred"][1]-raw[1]))>.003
    else:
        np.testing.assert_allclose(odd["beat"],3.*c*x*x,atol=6.e-8)
        np.testing.assert_allclose(results["full"][1],raw[1]+3.*x*c*c,atol=6.e-8)
        np.testing.assert_allclose(results["half"][1],raw[1]+1.5*x*c*c,atol=6.e-8)


@pytest.mark.parametrize("model",[linear,quadratic,cubic])
def test_silence_and_sparse_reference(model):
    x = np.zeros((2,cue.WIDTH),np.float32)
    ref = x.copy()
    ref[:,0] = 1.
    b = cue.backgrounds(x,ref)
    assert np.max(b["reference_plus"])==np.float32(cue.PEAK)
    assert cue.mixtures(x,b)[1]==1.
    y,_ = run(x,model,x,x)
    for k in ("full","half","reference","gain","diffuse"):
        assert np.array_equal(y[k],y["original"])


@pytest.mark.parametrize("level",[0.,1.e-8,.0005,.001,.01,.3,10.])
def test_gain_control(level):
    x = make(3,level)
    b = cue.backgrounds(x,-x)
    z,g = cue.mixtures(x,b)
    assert np.all(b["reference_plus"]==0.)
    assert 1.<=g<=4. and np.allclose(z["gain"],x.astype(np.float64)*g)
    assert np.array_equal(z["original"],x)
    if level and g<4.:
        wanted = np.mean(x.astype(np.float64)**2)+cue.LEVEL**2
        assert np.isclose(np.mean(z["gain"].astype(np.float64)**2),wanted,rtol=1.e-6,atol=0.)


@pytest.mark.parametrize("key",cue.ALONE)
def test_changed_polarity(key):
    x = make(4)
    b = cue.backgrounds(x,x)
    b[key][0,0] += .001
    with pytest.raises(ValueError):
        cue.mixtures(x,b)


@pytest.mark.parametrize("edit",["nan","missing","shape","mutate","dtype","unbalanced","names"])
def test_malformed_render(edit):
    x = make(7)
    b = cue.backgrounds(x,x)
    if edit=="names":
        b["incorrect"] = x
    def batch(waves):
        rows = [linear(t) for t in waves]
        if edit=="nan":rows[0][0,0,0] = np.nan
        if edit=="missing":rows.pop()
        if edit=="shape":rows[0] = rows[0][...,:123]
        if edit=="mutate":waves[1][0,0] = 123.
        if edit=="dtype":rows[1] = rows[1].astype(np.float64)
        if edit=="unbalanced":rows[1][3] += 1.
        return rows
    with pytest.raises(ValueError):
        cue.render_set(b,batch)


@pytest.mark.parametrize("edit",["length","inf","float64","mono","extra"])
def test_only_complete_excerpts(edit):
    x = make(4)
    if edit=="length":x = x[:,:-1]
    if edit=="inf":x[0,1] = -np.inf
    if edit=="float64":x = x.astype(np.float64)
    if edit=="mono":x = x[:1]
    if edit=="extra":x = x[None]
    with pytest.raises(ValueError):
        cue.separate(x,lambda waves:[linear(v) for v in waves])
