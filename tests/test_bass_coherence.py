import math

import numpy as np
import pytest
import torch

from stemgenrt.bass_coherence import CAP, CoherenceFeatures, CoherenceReadout, design, export_readout, solve_box


def test_normal_equations_and_box_active_bounds():
    rng = np.random.default_rng(187)
    x = rng.normal(size=(50, 8))
    gram = x.T @ x / len(x)
    cross = np.array([.4, -.8, .3, 0, .06, .002, .01, -.02])
    fit = solve_box(gram, cross)
    weights = np.asarray(fit["coefficients"])
    grad = (gram + fit["ridge"]*np.eye(8)) @ weights + cross
    assert np.max(np.abs(weights)) <= CAP and fit["objective_change"] < 0
    assert abs(weights[0]+CAP) < 1e-10 and abs(weights[1]-CAP) < 1e-10
    np.testing.assert_allclose(weights, np.clip(weights-grad, -CAP, CAP), atol=1e-9)
    with pytest.raises(ValueError):
        solve_box(np.eye(7), np.zeros(8))


def test_feature_sign_overlap_and_block_carry():
    torch.set_num_threads(1)
    features = CoherenceFeatures()
    gen = torch.Generator().manual_seed(41)
    b = torch.randn(2, 2, 128*13, generator=gen)*.1
    zeros = torch.zeros_like(b)
    dbv = torch.stack((zeros, b, zeros), 1)
    mix = b + b*torch.tensor([.5, -.5])[:,None,None]
    start = features.initial_state(2)
    carriers, curves, *end = features(mix, dbv, *start)
    assert curves[0,-1,4] > .75 and curves[1,-1,4] < -.75
    torch.testing.assert_close(curves[:,-1,2], curves[:,-1,4].abs())
    # Compute the physically aligned carrier independently with an ordinary sample convolution.
    j=np.arange(64);pole=math.exp(-2*math.pi*1500/44100)
    kernel=(j+1)*(j+2)*pole**j;kernel/=kernel.sum()
    ref=np.convolve(b[0,0].numpy(),kernel)[:b.shape[-1]]
    np.testing.assert_allclose(carriers[0,0,0].numpy(),ref,atol=3e-8)
    state=start
    parts=[]
    for a,z in ((0,128),(128,128*7),(128*7,128*13)):
        c, h, *state=features(mix[...,a:z], dbv[...,a:z], *state)
        parts.append((c,h))
    torch.testing.assert_close(carriers,torch.cat([p[0] for p in parts],dim=-1))
    torch.testing.assert_close(curves,torch.cat([p[1] for p in parts],dim=1))
    for got,want in zip(state,end,strict=True):
        torch.testing.assert_close(got,want)


@pytest.mark.parametrize("arm",["magnitude","signed"])
def test_deployed_readout_and_onnx_match_training_features(tmp_path, arm):
    ort = pytest.importorskip("onnxruntime")
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(81)
    m = CoherenceReadout(arm, np.linspace(-.07,.07,8)).eval()
    x = torch.randn(1,2,128*12,generator=gen)*.1
    dbv = torch.randn(1,3,2,x.shape[-1],generator=gen)*.07
    start = m.initial_state(1)
    carriers, curves, *_ = m.features(x, dbv, *start)
    want = dbv[:,1] + design(carriers,curves,arm) @ m.weights
    full, *_ = m(x,dbv,*start)
    torch.testing.assert_close(want,full[:,1],atol=1e-7,rtol=1e-6)
    assert torch.equal(full[:,3], x-((full[:,0]+full[:,1])+full[:,2]))
    torch.testing.assert_close(m(-x,-dbv,*start)[0],-full)
    torch.testing.assert_close(m(x.flip(1),dbv.flip(2),*start)[0],full.flip(2))
    path = tmp_path/"coherence.onnx"
    info=export_readout(m,path)
    opts=ort.SessionOptions();opts.intra_op_num_threads=opts.inter_op_num_threads=1
    session=ort.InferenceSession(str(path),opts,providers=["CPUExecutionProvider"])
    state=start
    ort_state=[z.numpy() for z in start]
    for n in range(0,x.shape[-1],128):
        block, estimates=x[...,n:n+128],dbv[...,n:n+128]
        expected=m(block,estimates,*state)
        actual=session.run(None,dict(zip(info["input_names"],[block.numpy(),estimates.numpy(),*ort_state],strict=True)))
        for a,b in zip(actual,expected,strict=True):
            np.testing.assert_allclose(a,b.numpy(),atol=5e-7,rtol=2e-5)
        assert np.array_equal(actual[0][:,3],block.numpy()-((actual[0][:,0]+actual[0][:,1])+actual[0][:,2]))
        state=expected[1:];ort_state=actual[1:]


def test_fitting_statistics_reconstruct_all_six_waveform_losses(monkeypatch):
    from stemgenrt import bass_coherence_training as train
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(96)
    frames = train.PREFIX + 2048
    x = torch.randn(4, 2, frames, generator=gen)*.1
    stems = torch.randn(4, 3, 2, frames, generator=gen)*.07
    w = np.linspace(-.05,.05,8)
    model = CoherenceReadout("signed", w)
    target = model(x, stems, *model.initial_state(4))[0]
    truth = train.examples(target[:,1,:,train.PREFIX:], x, stems)
    monkeypatch.setattr(train, "windows", lambda *a, **kw: [(x, stems, truth, None)])
    stats = train.artist_statistics({}, {}, "cpu", None, set())
    predicted = (stats["parent_error"] + 2*np.asarray(stats["cross"]["signed"])@w
                 + np.einsum("i,tij,j->t",w,stats["gram"]["signed"],w))
    assert np.all(np.asarray(stats["parent_error"]) > 1e-8)
    np.testing.assert_allclose(predicted,np.zeros(6),atol=1e-12)
