"""Exact, level-matched leading histories and an unchanged common suffix."""
import numpy as np
import pytest

from stemgenrt import leading_silence as lead


def render(x):
    drums = .125*x
    bass = -.25*x
    vocals = .375*x
    return np.stack([drums,bass,vocals,x-((drums+bass)+vocals)])


def signals(i):
    rng = np.random.default_rng(i)
    return rng.normal(size=(3,2,lead.WIDTH)).astype("f")*.03


@pytest.mark.parametrize("i",[0,1,63,64,65,91,92,138,139])
def test_exact_controls(i):
    x,d,v = signals(i)
    old = x.copy()
    prefixes = lead.prefixes(d,v,i)
    trial = lead.trials(x,prefixes)
    assert tuple(trial)==lead.SYSTEMS
    assert trial["silence"].shape==(2,186368)
    assert trial["restart"].shape==(2,55296)
    assert trial["short"].shape==(2,88064)
    assert np.array_equal(x,old)
    assert all(x[:,98304:].tobytes()==z[:,-55296:].tobytes() for z in trial.values())
    assert all(not np.any(trial[key][:,:-55296]) for key in ("silence","short"))
    assert trial["recorded"].tobytes()==x.tobytes()
    for label in ("noise","backing"):
        p=prefixes[label+"_plus"]
        assert np.array_equal(p,-prefixes[label+"_minus"])
        assert not np.any(p[:,-4096:]) and not np.any(p[:,:28672])
        assert np.sqrt(np.mean(np.square(p[:,28672:-4096].astype("d"))))==pytest.approx(.001,rel=1.e-6)
    d[:,98304:]=0
    v[:,98304:]=12.
    check=lead.prefixes(d,v,i)
    assert all(check[key].tobytes()==p.tobytes() for key,p in prefixes.items())
    assert lead.prefixes(d,v,(i+1)%140)["noise_plus"].tobytes()!=prefixes["noise_plus"].tobytes()


@pytest.mark.parametrize("start",[0,1,127,128,129,32768,98304,131071,131072,131073,131200,150000,153599,153600])
def test_restart_once(start):
    x,d,v=signals(1)
    x[:,:start]=0
    lengths=[]
    def called(t):
        lengths.append(t.shape[-1])
        return render(t)
    assert lead.leading_frames(x)==start
    out=lead.restart_after_silence(x,called)
    assert lengths==[lead.WIDTH-(131072 if start>=131072 else 0)]
    np.testing.assert_array_equal(render(x),out)


@pytest.mark.parametrize("n",[1,127,128,129,8192,131071,131072,131073,262144])
def test_quiet_audio_is_preserved(n):
    x=np.zeros((2,n),"f")
    x[1,min(n-1,lead.PREFIX-1)]=np.float32(1.e-20)
    calls=[]
    def active(y):
        calls.append(len(y[0]))
        return render(y)
    lead.restart_after_silence(x,active)
    assert calls==[n]
    if n==lead.PREFIX:
        x.fill(0.)
        assert not lead.restart_after_silence(x,active).any() and calls==[n]


@pytest.mark.parametrize("seed",[1,76,139])
def test_matched_batches(seed):
    x,d,v=signals(seed)
    trial=lead.trials(x,lead.prefixes(d,v,seed))
    batch=[]
    def all_stems(waves):
        batch.append([w.shape[-1] for w in waves])
        return [render(w) for w in waves]
    out=lead.matched(trial,all_stems)
    assert batch==[[153600,186368,55296,88064],[186368]*4]
    skipped=lead.restart_after_silence(trial["silence"],render)
    np.testing.assert_array_equal(skipped[...,lead.PREFIX:],out["restart"])
    for k in lead.SYSTEMS:
        assert lead.checked_tail(trial[k],k,out[k]).tobytes()==out["restart"].tobytes()


def test_silent_backing():
    x=np.zeros((2,lead.WIDTH),"f")
    p=lead.prefixes(x,x,13)
    assert not np.any(p["backing_plus"])
    assert np.any(p["noise_plus"])
    assert np.isfinite(lead.trials(x,p)["backing_minus"]).all()


def test_sparse_history_cannot_generate_a_large_click():
    x=np.zeros((2,lead.WIDTH),"f")
    x[0,800]=1.
    p=lead.prefixes(x,x,13)
    assert p["backing_plus"].max()==np.float32(.1)
    assert np.count_nonzero(p["backing_plus"])==1


@pytest.mark.parametrize("i",[-1,True,1.,140,400,None,"9"])
def test_invalid_excerpt(i):
    x,d,v=signals(4)
    with pytest.raises(ValueError):
        lead.prefixes(d,v,i)


@pytest.mark.parametrize("change",["nan","bad_dtype","short","tall","tail","start","noise","sign","skip",
                                    "suffix","count","residual","mono","cut","missing"])
def test_reject_bad_history(change):
    x,d,v=signals(8)
    saved=lead.prefixes(d,v,2)
    if change=="nan":saved["noise_plus"][0,-5000]=np.nan
    if change=="bad_dtype":saved["backing_plus"]=saved["backing_plus"].astype("d")
    if change=="short":x=x[:,:-1]
    if change=="tall":saved["backing_minus"]=np.pad(saved["backing_minus"],((0,0),(0,1)))
    if change=="tail":saved["noise_minus"][0,-1]=.01
    if change=="start":saved["backing_plus"][0,0]=.001
    if change=="noise":
        for key in ("noise_plus","noise_minus"):saved[key][:,30000]=0.
    if change=="sign":saved["backing_minus"][0,75000]=.001
    if change=="skip":saved.pop("noise_plus")
    if change=="mono":x=x[:1]
    with pytest.raises(ValueError):
        q=lead.trials(x,saved)
        if change=="cut":q["silence"]=q["silence"][:,1:]
        if change=="missing":q.pop("restart")
        def batches(waves):
            y=[render(z) for z in waves]
            if change=="residual":y[0][3,0,-1]+=.01
            if change=="count":y.pop()
            if change=="suffix":y[0]=y[0][...,128:]
            return y
        lead.matched(q,batches)
