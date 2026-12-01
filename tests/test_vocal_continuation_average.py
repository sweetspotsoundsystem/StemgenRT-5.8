import copy

import numpy as np
import pytest
import torch
from torch import nn

from stemgenrt import vocal_continuation_average as average
from stemgenrt.vocal_continuation_training import delta


def test_blend_rounds_once_without_mutating_parent_or_buffers():
    parent=nn.Linear(4,3)
    parent.register_buffer("fixed",torch.tensor([3.,5.]))
    candidates={k:copy.deepcopy(parent) for k in average.RECIPES}
    before={k:t.clone() for k,t in parent.state_dict().items()}
    with torch.no_grad():
        for i,m in enumerate(candidates.values()):
            for p in m.parameters():p.add_((i+1)*.123456789)
    for arm in average.ARMS:
        for a in average.STRENGTHS:
            output=average.blend(parent,candidates,arm,a)
            for n,value in output.named_parameters():
                selected=list(candidates) if arm=="four_recipe" else ["default"]
                values=[candidates[k].state_dict()[n].double() for k in selected]
                target=(before[n].double()*(1-a)+a*sum(values)/len(values)).float()
                torch.testing.assert_close(value,target,rtol=0,atol=0)
            assert torch.equal(output.fixed,before["fixed"])
    assert all(torch.equal(t,before[n]) for n,t in parent.state_dict().items())
    with pytest.raises(ValueError):average.blend(parent,candidates,"default",.1)


def test_artist_contrast_uses_raw_absent_and_boundary_power_direction():
    row={"roles":["parent","candidate"],"signal":[1.]*7,"errors":[[.5]*9,[.25]*9]}
    r=delta(row,"candidate","parent")
    assert (r[[0,1,2,3,5,6]]>3.).all() and (r[[4,7,8]]< -3.).all()
    np.testing.assert_allclose(r,-delta(row,"parent","candidate"),atol=1e-12)
