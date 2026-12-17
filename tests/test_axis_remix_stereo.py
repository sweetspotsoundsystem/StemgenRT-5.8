"""Independent complex arithmetic and direct mono playback checks."""
import pytest
import torch

from stemgenrt import stereo_axes as axes, window_spectrum as bank
from stemgenrt import axis_remix as model, axis_remix_metrics as metrics
from stemgenrt import axis_remix_evaluation as evaluation


def vectors(n,seed):
    gen = torch.Generator().manual_seed(seed)
    def sample(*shape):
        return torch.randn(2,n,*shape,generator=gen,dtype=torch.float64)
    return sample(bank.LOW,4,2,2),sample(bank.BANDS,24),sample(bank.BANDS,24),sample(3)


def native(x):
    return torch.view_as_complex(x.contiguous())


@pytest.mark.parametrize("seed",[0,1,2,78,90])
@pytest.mark.parametrize("n",[1,2,5])
def test_direct_complex_transfer(seed,n):
    z,m,s,gate = vectors(n,seed)
    lengths = torch.tensor(bank.WIDTHS).repeat_interleave(bank.GROUPS)
    def spectral(matrix,wave):
        kernels = native(matrix.reshape(2,n,bank.BANDS,3,4,2))
        return (kernels.repeat_interleave(lengths,2)@wave.unsqueeze(-1)).squeeze(-1)
    l,r = native(z).unbind(-1)
    mono = spectral(m,l+r)
    width = spectral(s,l-r)
    manual = .5*torch.stack((mono+width,mono-width),dim=-1)*gate[:,:,None,:,None]
    y = native(axes.transfer(z,m,s,gate))
    torch.testing.assert_close(y,manual.permute(0,1,3,4,2),atol=2.e-13,rtol=2.e-13)
    linked = axes.transfer(z,m,m,gate)
    torch.testing.assert_close(linked,bank.transfer(z,m,gate),atol=2.e-13,rtol=2.e-13)
    assert torch.equal(y.flip(-2),native(axes.transfer(z.flip(-2),m,s,gate)))


@pytest.mark.parametrize("mode",["pure_mono","pure_side","left","right","mixed","zero"])
@pytest.mark.parametrize("gain",[1.e-7,1.e-3,1.,10.])
def test_independent_normalization_and_phase_sign(mode,gain):
    z,*_ = vectors(2,255)
    z *= gain
    if mode=="pure_mono":z[...,1,:] = z[...,0,:]
    if mode=="pure_side":z[...,1,:] = -z[...,0,:]
    if mode=="left":z[...,1,:] = 0.
    if mode=="right":z[...,0,:] = 0.
    if mode=="zero":z.zero_()
    p,q = torch.tensor(bank.PAIRS)
    actual = axes.coherence(z,torch.stack((p,q)))
    assert torch.equal(actual,axes.coherence(z.flip(-2),torch.stack((p,q))))
    l,r = native(z).unbind(-1)
    side = (l-r)*(2.**-.5)
    cross = side[...,p]*side[...,q].conj()
    power = l.abs().square()+r.abs().square()
    floor = power.sum(-1).mean(2,keepdim=True)*1.e-4+bank.EPS
    widths = [w for w in bank.WIDTHS for _ in range(bank.GROUPS)]
    def pooled(t):
        return torch.stack([chunk.mean(2) for chunk in t.split(widths,dim=2)],dim=2)
    rms = (pooled(power)+floor.unsqueeze(-1)).sqrt()
    expected = pooled(cross)/(rms[...,p]*rms[...,q])
    torch.testing.assert_close(actual,torch.cat((expected.real,expected.imag),-1))
    assert actual.square().reshape(2,2,bank.BANDS,2,6).sum(-2).amax()<=1.+1.e-13
    assert bool(actual.count_nonzero())==(mode not in ("pure_mono","zero"))


@pytest.mark.parametrize("seed",[2,65,90,191])
@pytest.mark.parametrize("count",[1,128,512,1025,8192])
@pytest.mark.parametrize("axis",[0,1])
def test_mono_faders_directly_match_error_products(seed,count,axis):
    gen = torch.Generator().manual_seed(seed)
    start = 203
    wave = torch.randn(1,2,start+count,generator=gen)
    target = torch.randn(1,4,2,start+count,generator=gen)
    raw = {k:torch.randn(1,4,2,start+count,generator=gen) for k in metrics.METHODS}
    def fold(x):
        a,b = x[0,...,start:].double().unbind(-2)
        return .5*(a+(-1.)**axis*b)
    sums = evaluation.axis_evidence(raw,wave,target,start)
    ref = torch.tensor(sums["reference"][axis],dtype=torch.float64)
    torch.testing.assert_close(ref[0],2.*fold(wave).square().sum())
    torch.testing.assert_close(ref[1:],2.*fold(target).square().sum(-1))
    for k,y in raw.items():
        e = fold(y)-fold(target)
        values = torch.tensor(sums["errors"][k][axis],dtype=torch.float64)
        torch.testing.assert_close(values[:4],2.*e.square().sum(-1))
        d,b,v,_,db,dv,bv = values
        db,dv,bv = .5*(db-d-b),.5*(dv-d-v),.5*(bv-b-v)
        gram = torch.tensor([[d,db,dv],[db,b,bv],[dv,bv,v]],dtype=torch.float64)
        gains = torch.rand(20,4,generator=gen,dtype=torch.float64)
        u = gains[:,:3]-gains[:,3:]
        torch.testing.assert_close(gram,2.*e[:3]@e[:3].T)
        torch.testing.assert_close((u@gram*u).sum(-1),2.*(u@e[:3]).square().sum(-1))
        y[...,:start] = float("nan")
    assert sums==evaluation.axis_evidence(raw,wave,target,start)


@pytest.mark.parametrize("fault",["absent","extra","order","misaligned","dtype","start","end",
                                   "short","wave","targets","nonfinite","grad","bool"])
def test_reject_invalid_axis_inputs(fault):
    x = torch.ones(1,2,65)
    y = torch.zeros(1,4,2,65)
    raw = {k:y.clone() for k in metrics.METHODS}
    offset = 1
    if fault=="absent":raw.pop("joint")
    if fault=="extra":raw["other"] = y
    if fault=="order":raw = dict(reversed(list(raw.items())))
    if fault=="misaligned":raw["local"] = y[...,1:]
    if fault=="dtype":raw["split"] = y.double()
    if fault=="start":offset = -1
    if fault=="end":offset = 65
    if fault=="short":x = x[...,1:]
    if fault=="wave":x.zero_().add_(float("inf"))
    if fault=="targets":y[:,0] = float("nan")
    if fault=="nonfinite":raw["release"][:,3] = float("inf")
    if fault=="grad":x.requires_grad_(True)
    if fault=="bool":offset = False
    with pytest.raises((ArithmeticError,ValueError)):
        evaluation.axis_evidence(raw,x,y,offset)


@pytest.mark.parametrize("arm",model.ARMS)
def test_control_is_the_same_training_objective_for_all_arms(arm):
    from stemgenrt import axis_remix_training as experiment, window_remix_training as original
    assert experiment.targets is original.targets
    assert experiment.objective is original.objective
    assert experiment.TRAINING["geometry"][model.ARMS.index(arm)]==model.specification(arm)
    assert metrics.RULE["axis_audit"]["reference"]=="local"
    assert model.specification(arm)["added_dense_macs_per_hop"]<=13252672*metrics.RULE["maximum_dense_fraction"]


def mock_axes():
    reference = torch.arange(1,11,dtype=torch.float64).reshape(2,5)
    scale = {"release":1.,"local":.5,"joint":.25,"split":.5}
    err = {k:[[v]*4+[2.*v]*3,[.5*v]*4+[v]*3] for k,v in scale.items()}
    stats = dict(reference=reference.tolist(),errors=err)
    whole = dict(mix=7.,target=[9.,11.,13.,15.],error={k:[1.5*v]*4 for k,v in scale.items()})
    return dict(axis_energy=stats,whole=whole,rhythm_energy={k:[1.5*v]*2 for k,v in scale.items()},
                mixed_energy={k:[3.*v,3.*v,4.5*v,4.5*v] for k,v in scale.items()})


@pytest.mark.parametrize("fault",["shape","negative","order","target","dry","pair","error","gram","nan"])
def test_energies_must_agree_before_averaging(fault):
    row = mock_axes()
    stats = row["axis_energy"]
    y = stats["errors"]["joint"]
    assert metrics.checked_axes(row).shape==(4,2,4)
    if fault=="shape":stats["reference"][0].pop()
    if fault=="negative":y[0][0] = -1.
    if fault=="order":stats["errors"] = dict(reversed(list(stats["errors"].items())))
    if fault=="target":row["whole"]["target"][3] += .01
    if fault=="dry":row["whole"]["mix"] += .01
    if fault=="pair":row["mixed_energy"]["joint"][0] += .1
    if fault=="error":y[0][1] += .1
    if fault=="gram":
        y[0][4] = 0.
        y[1][4] = .75
    if fault=="nan":y[0][0] = float("nan")
    with pytest.raises(ValueError):
        metrics.checked_axes(row)


def test_folded_summaries_keep_original_strata(monkeypatch):
    import math
    monkeypatch.setattr(metrics.common.base,"REPEATS",10)
    groups = {k:[dict(artist=f"{k} {root} {i}",root=root)
                 for root,n in metrics.data.ROOTS[k].items() for i in range(n)] for k in metrics.data.PANELS}
    pairs = metrics.data.assign(groups)
    for dataset,views in ((groups,("natural",)),(pairs,("fade","cut"))):
        for rows in dataset.values():
            for item in rows:
                item["cuts"] = [{k:mock_axes() for k in views} for _ in range(2)]
    summary = metrics.axis_report(groups,pairs)
    assert summary["nonnegative_mono"]
    for p,panel in summary["panels"].items():
        for view,values in panel.items():
            n = metrics.data.SIZES[p]//(1 if view=="natural" else 2)
            for axis,s in (("mono",1.),("difference",.5)):
                table = values[axis]
                assert table["cues"]==table["increment"]
                row = table["increment"]["four"]
                floor = 7.e-8
                assert row["n"]==row["wins"]==n
                assert row["mean"]==pytest.approx(10.*math.log10((s*.5+floor)/(s*.25+floor)))
    with pytest.raises(ValueError):
        metrics.axis_report(groups,{})
    pairs["studio"].pop()
    with pytest.raises(ValueError):
        metrics.axis_report(groups,pairs)
