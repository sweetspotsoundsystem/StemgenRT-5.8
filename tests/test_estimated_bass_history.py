"""Signal controls for the estimated-history Bass experiment."""
import math
import pytest
import torch

from stemgenrt import estimated_bass_history as change
from stemgenrt import estimated_history_evaluation as job

cfg = change.cfg


def signal(seed,frames=change.KEEP):
    return torch.randn((2,frames),generator=torch.Generator().manual_seed(seed))*.03


@pytest.mark.parametrize("ratio,expected",[(0.,.5),(.1,.5),(.25,.5),(.375,.375),(.5,.25),(.625,.125),
                                            (.75,0.),(.9,0.),(1.,0.),(2.,0.)])
def test_fixed_drop_weight(ratio,expected):
    assert math.isclose(change.weight(1.,ratio**2),expected)
    assert change.weight(0.,ratio**2)==0.
    assert change.weight(change.OBSERVE*change.FLOOR,0.)==0.


@pytest.mark.parametrize("before,after",[(-1.,0.),(0.,-1.),(math.nan,0.),(0.,math.inf)])
def test_bad_gate(before,after):
    with pytest.raises(ValueError):
        change.weight(before,after)


@pytest.mark.parametrize("value",[0.,.1,.25,.5,.75,1.])
def test_delayed_prefix_alignment(value):
    mix = signal(81,cfg.SWAP)
    prediction = torch.ones_like(mix)
    prediction[:,:cfg.HOP] = -10.
    prediction[:,cfg.CUT+cfg.HOP:] = value
    originals = mix.clone(),prediction.clone()
    versions,event = change.prefixes(mix,prediction)
    assert event["before"]==change.OBSERVE*2
    assert abs(event["after"]-2*change.OBSERVE*value**2)<1.e-4
    assert abs(event["gate"]-max(0.,min(.5,.75-value)))<1.e-6
    assert event["scale"]==1.
    first = cfg.CUT-cfg.CROSSFADE
    for name,trial in versions.items():
        assert torch.equal(trial[:,cfg.CUT-1:],mix[:,cfg.CUT-1:])
        if name=="silent_history":assert not trial[:,:first].count_nonzero()
        if name=="scaled_history":assert torch.equal(trial,mix)
    assert torch.equal(versions["estimated"][:,:first],mix[:,:first]-1.)
    assert torch.equal(mix,originals[0]) and torch.equal(prediction,originals[1])


@pytest.mark.parametrize("seed",range(4))
def test_calibrated_history_level(seed):
    mix = signal(seed,cfg.SWAP)
    estimate = torch.roll(mix*.5,cfg.HOP,-1)
    versions,event = change.prefixes(mix,estimate)
    assert math.isclose(event["scale"],.5)
    assert torch.equal(versions["estimated"],versions["scaled_history"])
    assert torch.equal(versions["estimated"][:,:cfg.CUT-cfg.CROSSFADE],mix[:,:cfg.CUT-cfg.CROSSFADE]*.5)


@pytest.mark.parametrize("kind",change.CONDITIONS)
def test_waveform_stimuli(kind):
    media = {"mixture":signal(3,cfg.LENGTH),"bass":signal(4,cfg.LENGTH)}
    x,absent,t = job.stimuli(media,kind)
    assert torch.equal(x[...,cfg.CUT:],absent[...,cfg.CUT:])
    assert not torch.equal(x[...,:cfg.CUT],absent[...,:cfg.CUT])
    assert torch.equal(absent[0,:,:cfg.CUT-cfg.CROSSFADE],
                       (media["mixture"]-media["bass"])[:,:cfg.CUT-cfg.CROSSFADE])
    if kind=="natural":
        assert torch.equal(x[0],media["mixture"])
        assert torch.equal(t,media["bass"])
    else:
        assert torch.equal(t,media["bass"]*(.25 if kind=="quiet" else 0.))
        assert torch.equal(x[0,:,cfg.CUT:],(media["mixture"]-media["bass"]+t)[:,cfg.CUT:])


@pytest.mark.parametrize("gate",[0.,.01,.125,.25,.33,.5])
def test_direction_and_taper(gate):
    x = signal(17)
    controls = {name:signal(j) for j,name in enumerate(
        ("estimated","global_only","scaled_history","silent_history","oracle"))}
    y,gaps = change.combine(x,controls,gate)
    assert gaps==0 and tuple(y)==change.NAMES
    assert torch.equal(y["ordinary"],x)
    assert torch.equal(y["estimated"],change.blend(x,controls["estimated"],gate))
    assert torch.equal(y["estimated"][:,256:-256],
                       (x.double()+(controls["estimated"].double()-x)*gate).float()[:,256:-256])
    assert torch.equal(y["always"],(.5*(x.double()+controls["estimated"])).float())
    assert torch.equal(y["estimated"][:,0],y["ordinary"][:,0])
    assert torch.equal(y["estimated"][:,-1],y["ordinary"][:,-1])
    assert torch.equal(y["unblended"],controls["estimated"])
    first = y["estimated"].clone()
    controls["oracle"] = signal(132)
    result,_ = change.combine(x,controls,gate)
    assert torch.equal(first,result["estimated"])
    assert not torch.equal(result["oracle_half"],y["oracle_half"])
    for source,target,level in zip(x.split(128,-1),first.split(128,-1),y["level"].split(128,-1),strict=True):
        expected = source.double()*math.sqrt(change.energy(target)/change.energy(source))
        torch.testing.assert_close(level,expected.float(),rtol=2.e-7,atol=1.e-12)


@pytest.mark.parametrize("segment",[0,1,2,200,470,689])
def test_zero_energy_hop_cannot_be_rescaled(segment):
    x,y = signal(8),signal(9)
    section = slice(128*segment,128*(segment+1))
    x[:,section] = 0.
    out,gaps = change.match_level(x,y)
    assert gaps==1 and not out[:,section].count_nonzero()
    y[:,section] = 0.
    _,gaps = change.match_level(x,y)
    assert gaps==0


@pytest.mark.parametrize("edit",["size","dtype","missing","bad_gate","nan","length","mono"])
def test_reject_corrupt_input(edit):
    raw = signal(5)
    controls = {k:signal(91) for k in ("estimated","global_only","scaled_history","silent_history","oracle")}
    x = controls["estimated"]
    gate = .4
    if edit=="size":raw = raw[:-1]
    if edit=="dtype":raw = raw.double()
    if edit=="missing":controls.pop("global_only")
    if edit=="bad_gate":gate = .51
    if edit=="nan":x[0,17] = math.nan
    if edit=="length":controls["estimated"] = x[:,:-1]
    if edit=="mono":controls["oracle"] = x[0]
    with pytest.raises(ValueError):
        change.combine(raw,controls,gate)
