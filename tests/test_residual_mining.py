import numpy as np
import pytest
import torch

from stemgenrt import residual_mining as model


def test_known_clean_other_changes_only_the_reference_diagnostic(monkeypatch):
    wave=torch.linspace(-.25,.45,900).reshape(1,2,-1)
    def base(peers,mix,device):
        return .25*mix,.2*mix,.1*mix,{"second_pass":.05*mix}
    def separate(child,mix,device):
        return .3*mix+.2*mix.square()
    monkeypatch.setattr(model.cascade,"outputs",base)
    monkeypatch.setattr(model.cascade,"stream",separate)
    peers={k:k for k in ("drums","bass","vocals")}
    _,sources,a=model.signals(peers,wave,"cpu",.5,model.ARMS,wave)
    _,_,b=model.signals(peers,wave,"cpu",.5,model.ARMS,-wave)
    for k in model.PRACTICAL:
        assert all(torch.equal(x,y) for x,y in zip(a[k],b[k]))
    torch.testing.assert_close(a["odd"][0],.3*sources[3])
    assert not torch.equal(a["reference_background"][0],b["reference_background"][0])
    with pytest.raises(ValueError,match="reference-free"):
        model.render(peers,wave,"cpu",.5,torch.ones(3),"reference_background")


def test_residual_streaming_prime_tail_and_reset_match_aligned_odd_estimates():
    class Base:
        def run(self,names,x):
            old=x["old"];stems=np.stack((.1*old,.2*old,.1*old,.6*old),1)
            return stems,x["new"],x["wave"].copy()
    class Residual:
        def run(self,names,x):
            old=x["prior"];leaf=.5*old+old**2
            return np.stack((leaf,leaf,leaf,old-3*leaf),1),x["wave"].copy()
    shape=(1,2,128)
    common=dict(sample_rate=44100,hop_samples=128,child_weight_sha256={"verified":"synthetic"})
    first=common|dict(arm="second_pass",graph_alignment_samples=256,interface=dict(input_names=["wave","n","old","new"],input_shapes=[shape,(1,),shape,shape]))
    second=common|dict(graph_alignment_samples=128,interface=dict(input_names=["wave","prior"],input_shapes=[shape,shape]))
    weights=[.2,.4,.6]
    engine=model.ResidualMiningSession(Base(),first,Residual(),second,"odd",weights)
    wave=np.linspace(-.5,.4,256,dtype=np.float32).reshape(shape)
    zero=np.zeros_like(wave)
    def run():
        return [engine.step(a,n) for a,n in ((wave,128),(wave,7),(zero,0),(zero,0),(zero,0))]
    data=run();engine.reset()
    assert all(np.array_equal(a,b) for a,b in zip(run(),data))
    assert not np.any(data[:3])
    for i,n in ((3,128),(4,7)):
        real=wave.copy();real[...,n:]=0
        expected=np.stack([real*(b+w*.3) for b,w in zip((.1,.2,.1),weights)],1)
        np.testing.assert_allclose(data[i][:,:3],expected,atol=4e-8)
        np.testing.assert_array_equal(data[i][:,3],real-((data[i][:,0]+data[i][:,1])+data[i][:,2]))
