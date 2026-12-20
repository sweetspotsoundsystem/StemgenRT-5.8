import numpy as np
import pytest
import torch

from stemgenrt import rotated_stereo_basis as model
from stemgenrt.rotated_basis_training import select,tuples


def test_each_basis_has_a_physical_inverse_and_preserves_stereo_energy():
    wave=torch.randn(2,3,2,1029,generator=torch.Generator().manual_seed(485))*.2
    for op in ("identity","polarity","mid_side","positive","negative"):
        trans=model.transform(wave,op)
        torch.testing.assert_close(model.transform(trans,op,inverse=True),wave,rtol=2e-6,atol=4e-8)
        torch.testing.assert_close(trans.double().square().sum(-2),wave.double().square().sum(-2),rtol=2e-7,atol=1e-14)
    settings=tuples()
    assert len(set(settings))==125 and settings[0]==(0.,0.,0.) and settings[-1]==(1.,1.,1.)
    with pytest.raises(RuntimeError,match="CUDA"):select([],"mid_side","cpu")


def test_independent_basis_states_match_a_nonlinear_stereo_separator_on_partial_hops():
    class Graph:
        def run(self,names,x):
            old=x["old"];d=.2*old+.04*old**2;b=.15*old-.035*old[...,::-1]**2;v=.3*old+.01*abs(old)
            return np.stack((d,b,v,old-((d+b)+v)),1),x["new"],x["input"]
    shape=(1,2,128)
    info=dict(arm="second_pass",graph_alignment_samples=256,sample_rate=44100,hop_samples=128,
              interface=dict(input_names=["input","valid","old","new"],input_shapes=[shape,[1],shape,shape]))
    rng=np.random.default_rng(606)
    x=rng.normal(0,.12,shape).astype(np.float32)
    strength=[.25,.5,1.]
    for arm in model.ARMS:
        engine=model.RotatedBasisSession(Graph(),info,arm,strength)
        def run():
            return [engine.step(k,n) for k,n in [(x,128),(x,39),(np.zeros_like(x),0),(np.zeros_like(x),0)]]
        waves=run();engine.reset()
        assert not np.any(waves[:2]) and not np.any(waves[-1][...,39:])
        for a,b in zip(waves,run(),strict=True):np.testing.assert_array_equal(a,b)
        for output,n in ((waves[2],128),(waves[3],39)):
            wave=x.copy();wave[...,n:]=0;wave=torch.from_numpy(wave);preds={}
            for op in ("identity",*model.VIEWS[arm]):
                transformed=model.transform(wave,op).numpy()
                y,*_=Graph().run(None,{"old":transformed,"new":transformed,"input":transformed})
                preds[op]=model.transform(torch.from_numpy(y[:,:3,...,:n]),op,inverse=True)
            base=preds["identity"];m=wave[...,:n]
            expected=model.apply(m,base,model.endpoint(m,base,preds,arm),torch.tensor(strength))
            model.stems.certify(m,base,expected)
            np.testing.assert_allclose(output[:,:3,...,:n],expected.numpy(),atol=3e-8)
            np.testing.assert_array_equal(output[:,3],wave.numpy()-((output[:,0]+output[:,1])+output[:,2]))
