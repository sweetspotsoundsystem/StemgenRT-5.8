from types import SimpleNamespace

import numpy as np
import pytest
import torch

from stemgenrt import parallel_residual_vocals as early, vocal_correction_shrinkage as shrink
from stemgenrt import vocal_guide_cancellation as guide
from stemgenrt.vocal_guide_evaluation import criteria


class Graph:
    def __init__(self, parent=False):
        self.parent = parent

    def get_inputs(self):
        return [SimpleNamespace(name=k,shape=(1,2,128)) for k in ("audio","recent")]

    def run(self, outputs, inputs):
        x,prev = inputs["audio"],inputs["recent"]
        if self.parent:
            d,b,v = .125*prev,.25*prev,.375*prev
            stems = np.stack((d,b,v,prev-((d+b)+v)),1)
        else:
            stems = (prev*np.abs(prev))[:,None]
        return [stems,x.copy()]


@pytest.mark.parametrize("arm", guide.ARMS)
def test_guided_native_stream_uses_the_aligned_guide_and_owns_each_recurrent_state(arm):
    x = np.random.default_rng(78).normal(size=(1,2,128)).astype("float32")
    y = x[...,::-1].copy()
    knots = torch.full((3,),.75,dtype=torch.float64)
    graph = Graph()
    with guide.GuidedSession(Graph(True),Graph(),graph,.53,knots) as host:
        host.arm = arm
        first_pass_voice = .375*x
        input_guide = .5*first_pass_voice
        residual = x-((.125*x+.25*x)+first_pass_voice)
        joint = residual+input_guide
        for i in range(2):
            host.reset()
            blocks=[host.step(x),host.step(y,35),host.step(y*0,0),host.step(y*0,0)]
            assert not np.any(blocks[:2]) and not np.any(blocks[3][...,35:])
            assert host.donor.state[0] is not host.guide_branch.state[0]
            extra = joint*abs(joint)-(input_guide if arm=="direct_guide" else input_guide*abs(input_guide))
            m,v=torch.from_numpy(x),torch.from_numpy(first_pass_voice)
            frac,_=shrink.activity(m,v,torch.zeros((1,2,15),dtype=torch.float64))
            expected=early.correction(m,v,torch.from_numpy(extra),frac,knots)
            np.testing.assert_array_equal(expected.numpy(),blocks[2][:,2])
            for w,out in ((x,blocks[2]),(y[...,:35],blocks[3][...,:35])):
                np.testing.assert_array_equal(out[:,3],w-((out[:,0]+out[:,1])+out[:,2]))
            if i:np.testing.assert_array_equal(blocks,saved)
            else:saved=blocks


def test_response_removal_cancels_an_isolated_guide_and_requires_its_prediction():
    voice=torch.arange(6,dtype=torch.float32)
    same=(voice*.5).square()
    assert torch.equal(guide.remove_guide(same,voice,same,"guide_response"),torch.zeros_like(voice))
    assert torch.equal(guide.remove_guide(same,voice,None,"direct_guide"),same-.5*voice)
    with pytest.raises(ValueError):
        guide.remove_guide(same,voice,None,"guide_response")


def test_extra_call_must_improve_on_the_five_call_control():
    names=("vocals","other","four_stems","drums","bass","drums_solo","drums_absent","bass_solo","bass_absent","vocals_solo","vocals_absent")
    tab={n:dict(mean=0. if n in ("drums","bass") else .02,ci975=[.01,.03]) for n in names}
    pair={"vocals":{"mean":-.001},"four_stems":{"mean":.002}}
    panels={"transfer":{"guide_response_vs_parallel":tab,"guide_response_vs_direct_guide":pair},
            "development":{"guide_response_vs_parallel":tab}}
    assert all(criteria(panels,"guide_response").values())
    pair["four_stems"]["mean"]=0.
    assert not criteria(panels,"guide_response")["extra_call"]
