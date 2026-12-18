"""Check paired effects and the power target with analytic synthetic fixtures."""
import numpy as np
import pytest
import torch

from stemgenrt import recurrent_screen_evaluation as score
from stemgenrt import recurrent_screen_training as train


@pytest.mark.parametrize("batch",[1,2,4])
@pytest.mark.parametrize("n",[1,127,128,129,8192])
def test_label_mismatch_is_irreducible_when_outputs_sum_to_the_input(batch,n):
    rng = torch.Generator().manual_seed(16)
    labels = torch.randn((batch,4,2,n),generator=rng,dtype=torch.double)
    dry = torch.randn((batch,2,n),generator=rng,dtype=torch.double)
    exact = labels.sum(1)
    assert not score.conservation_bound(exact,labels).any()
    estimate = labels+(dry-exact)[:,None]*.25
    torch.testing.assert_close(estimate.sum(1),dry)
    power = score.conservation_bound(dry,labels)
    torch.testing.assert_close((estimate-labels).square().sum((1,2,3)),power)
    change = labels[:,2]*.01
    estimate[:,0] += change
    estimate[:,1] -= change
    assert ((estimate-labels).square().sum((1,2,3))>=power).all()


@pytest.mark.parametrize("n",[0,1,3,5])
def test_bound_requires_four_stems(n):
    with pytest.raises(ValueError):score.conservation_bound(torch.zeros(1,2,17),torch.zeros(1,n,2,17))


def case(view,ratio):
    target = [1.]*4
    for i,name in enumerate(score.metrics.ROLES):
        if view==name+"_solo":target=[float(j==i) for j in range(4)]
        if view==name+"_absent":target[i]=0.
    values = {k:[ratio if k=="joint" else 1.]*4 for k in score.METHODS}
    info = dict(target=target,mix=3.,error=values)
    return dict(whole=info,conservation=0.)


def fixture(panel,ratio):
    def units(views):
        return [dict(root=root,cuts=[{v:case(v,ratio) for v in views} for _ in range(2)])
                for root in score.data.ROOTS[panel] for _ in range(4)]
    return units(score.SINGLE),units(score.data.masks.MODES)


@pytest.mark.parametrize("panel",score.data.PANELS)
@pytest.mark.parametrize("ratio",[.01,.012,.5,1.,1.05])
def test_identical_power_proportions_are_distinct_from_db_gates(panel,ratio):
    rows,pairs = fixture(panel,ratio)
    result = score.screen_card(panel,rows,pairs)
    gain = result["ordinary"]["joint"]["start"]
    assert gain["mean"]==pytest.approx(-10*np.log10(ratio),abs=2.e-5)
    assert gain["n"]==8 and gain["wins"]==(8 if ratio<1. else 0)
    assert result["matched"]==(ratio<.95)
    assert result["hundredfold"]==(ratio<=.01)
    assert result["total"]["fraction"]["joint"]==pytest.approx(ratio)


@pytest.mark.parametrize("fault",["controls","transitions","recurrent","stems","workers"])
def test_one_bad_dimension_is_not_hidden_by_the_average(fault):
    rows,pairs = fixture("studio",.5)
    for row in pairs if fault=="transitions" else rows:
        for cut in row["cuts"]:
            def errors(view):
                return cut[view]["whole"]["error"]
            if fault=="controls":errors("drums_absent")["joint"][0]=2.
            if fault=="transitions":errors("fade")["joint"]=[1.1]*4
            if fault=="stems":errors("natural")["joint"][2]=1.1
            if fault=="recurrent":errors("natural")["aligned"]=[.5]*4
            if fault=="workers":errors("natural")["workers"]=[.4]*4
    result = score.screen_card("studio",rows,pairs)
    assert not result["matched"] and not result["gates"][fault]


def test_selection_is_determined_before_scoring():
    rows,_ = fixture("commercial",1.)
    assert score.controls(rows*2)==set(range(8))
    with pytest.raises(ValueError):score.controls(rows[:7])
    assert score.PROGRAM["measurements"]==1362
    assert score.PROGRAM["bootstrap"]==20000
    with pytest.raises(ValueError):score.outcomes({},{})


@pytest.mark.parametrize("operation",["fit","score","variants","batch"])
def test_cuda_guard_precedes_all_work(tmp_path,operation,monkeypatch):
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    p = dict(gpu_uuid="denied",stop_files=[])
    functions = dict(fit=train.fit,score=score.score,variants=score.variants,batch=score.score_batch)
    with pytest.raises(RuntimeError):functions[operation](p,"",tmp_path,{})
    assert not list(tmp_path.iterdir())
