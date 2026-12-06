import numpy as np
import pytest
import torch

from stemgenrt import source_consistency as response
from stemgenrt.source_consistency_evaluation import compare_rows


def test_source_polarity_preserves_backing_and_exact_bass_truth():
    g=torch.Generator().manual_seed(109)
    b,d,h=[torch.randn(2,512,generator=g)*.2 for _ in range(3)]
    w,t,gain=response.polarity_views({"mixture":(d+b)+h,"bass":b,"drums":d},128)
    assert gain<=1 and w.abs().max()<=.950001
    for j,(bd,dd) in enumerate(((1,1),(1,-1),(-1,1),(-1,-1))):
        torch.testing.assert_close(w[j],(h+bd*b+dd*d)*gain,atol=3e-7,rtol=2e-7)
        torch.testing.assert_close(t[j],(bd*b*gain)[:,128:])


@pytest.mark.parametrize("mode",["sustain","polarity"])
def test_registered_contrast_is_zero_on_true_labels_and_detects_drum_leak(mode):
    b=torch.linspace(-.9,.9,128).expand(2,-1)
    d=torch.ones_like(b)*.25
    keep=torch.zeros(128,dtype=torch.bool);keep[32:80]=True
    alternate=b*1.5 if mode=="sustain" else -b
    y=torch.stack((b,b,alternate,alternate))
    assert response.contrast_energy(y,keep,mode)==0
    y[1]+=d;y[3]+=d
    assert response.contrast_energy(y,keep,mode)>0
    y[1,:,32:80]-=d[:,32:80];y[3,:,32:80]-=d[:,32:80]
    assert float(response.contrast_energy(y,keep,mode))<1e-14


def test_artist_level_comparison_weights_corpora_equally():
    def row(root,ratio):
        return dict(item={"root":root},probe_frames=128,probes=[],
                    song=dict(frames=128,signal=[256.]*4,errors={"parent":[1.,ratio,1.,1.],"difference":[1.]*4}),
                    challenge=[dict(scored_values=256,reference_power=.1,errors={"parent":ratio,"difference":1.})])
    out=compare_rows([row("a",10.),row("a",10.),row("b",1.)],"difference","parent",623)
    np.testing.assert_allclose(out["bass_sdr"]["ci95"],[5.,5.])
    assert out["contrast_reduction"]["mean"]==5. and out["drums_bass_sdr"]["mean"]==2.5
    assert out["bass_solo"]["mean"] is None
