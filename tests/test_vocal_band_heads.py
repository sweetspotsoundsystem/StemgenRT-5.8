import copy

import pytest
import torch

from stemgenrt import vocal_band_heads as heads, vocal_band_training as training
from stemgenrt.banded import BandSeparator


def test_native_band_selection_copies_each_complex_output_and_keeps_one_trunk():
    base=BandSeparator(sources=("vocals",),band_width=16,global_width=16,layers=1).eval()
    donors=tuple(copy.deepcopy(base) for _ in range(3))
    with torch.no_grad():
        for i,child in enumerate(donors):
            for layer in child.backbone.mask_heads:
                layer.weight.add_(.02*i);layer.bias.add_(.2*i)
    mix=heads.compose(donors,(2,0,1))
    for group,((first,last,_),layer) in enumerate(zip(mix.backbone.groups,mix.backbone.mask_heads,strict=True)):
        for row,band in enumerate(range(first,last)):
            left=mix.backbone.edges[band]
            origin=donors[2 if left<16 else (0 if left<96 else 1)].backbone.mask_heads[group]
            assert torch.equal(layer.weight[row],origin.weight[row]) and torch.equal(layer.bias[row],origin.bias[row])
    assert torch.equal(mix.backbone.local[0].weight_hh_l0,base.backbone.local[0].weight_hh_l0)
    assert len(heads.choices())==27 and heads.choices()[:3]==[(0,0,0),(1,1,1),(2,2,2)]
    with pytest.raises(ValueError):heads.compose(donors,(0,3,0))
    with pytest.raises(RuntimeError,match="CUDA"):training.select([], "band_donors","cpu")


def test_calibration_views_have_the_correct_ordinary_isolated_and_muted_truth():
    sample={k:torch.full((2,17),v) for k,v in (("drums",.1),("bass",.2),("vocals",.3),("other",.4),("mixture",1.))}
    w,truth=training.views(sample)
    torch.testing.assert_close(w.sum((1,2))/34,torch.tensor([1.,.3,.7]))
    torch.testing.assert_close(sum(truth.values()),w)
    assert torch.count_nonzero(truth["vocals"][2])==0 and torch.count_nonzero(truth["other"][1])==0
