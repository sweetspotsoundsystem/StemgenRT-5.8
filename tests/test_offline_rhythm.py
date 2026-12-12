"""Fixed offline projection tests. No model training or parameter updates."""
import copy

import pytest
import torch

from stemgenrt import offline_rhythm as wide, offline_rhythm_evaluation as trial
from stemgenrt import pair_protection as guard, rhythm_sum as rhythm, smooth_rhythm as short


def sample(n):
    g = torch.Generator().manual_seed(4126)
    mix = .1*torch.randn(1,2,n,generator=g)
    base = rhythm.pack(mix,*torch.randn(3,1,2,n,generator=g)*.06)
    peer = torch.randn(base.shape,generator=g)*.1
    return mix,base,peer


def test_low_band_and_endpoint_constraints():
    q = wide.basis("cpu")
    assert q.shape==(4096,45)
    assert not q[[0,-1]].count_nonzero()
    torch.testing.assert_close(q.T@q,torch.eye(45,dtype=q.dtype),atol=1.e-13,rtol=0.)
    # Even extension gives the cosine coefficients independently.
    coeff = torch.fft.rfft(torch.cat((q,q[1:-1].flip(0)),0),dim=0)
    assert coeff.imag.abs().max()<1.e-10 and coeff[47:].abs().max()<1.e-10
    assert 46*44100/(2*4095) < 250 < 47*44100/(2*4095)


@pytest.mark.parametrize("n",[1,25,128,4095,4096,4099,8192,8465])
def test_float_protection_and_short_tail(n):
    mix,base,joint = sample(n)
    raw = wide.proposals(mix,base,joint)["stronger"]
    actual = wide.protect(mix,base,raw)
    assert torch.equal(actual[:,2],base[:,2])
    assert torch.equal(actual[:,3],mix-((actual[:,0]+actual[:,1])+actual[:,2]))
    for j in range(0,n,4096):
        sl = slice(j,j+4096)
        x,y,p = mix[...,sl],base[...,sl],actual[...,sl]
        assert guard.inward(p,y,x[:,None]).all()
        assert torch.equal(p[...,[0,-1]],y[...,[0,-1]])
        torch.testing.assert_close(wide.protect(x,y,raw[...,sl]),p,atol=6.e-8,rtol=1.e-6)
        if x.size(-1)<4096:
            assert torch.equal(y[:,1],p[:,1])
        else:
            q = wide.basis(x.device)
            delta = p[:,1].double()-y[:,1].double()
            assert delta.count_nonzero()
            torch.testing.assert_close((delta@q)@q.T,delta,atol=5.e-8,rtol=0.)
    assert torch.equal(wide.protect(mix,base,base),base)


def test_zero_fixed_and_invalid_waveforms():
    mix,y,j = sample(4096*2)
    raw = wide.proposals(mix,y,j)["hybrid"]
    assert torch.equal(wide.protect(mix,y,raw,fixed_bass=True)[:,1],y[:,1])
    silent = torch.zeros_like(y)
    raw[:,2].zero_()
    assert torch.equal(wide.protect(mix*0.,silent,raw),silent)
    with pytest.raises(ValueError):
        wide.protect(mix,y,raw)
    with pytest.raises(ValueError):
        wide.protect(mix,y,y*float("inf"))


def test_matched_control_and_separate_certificate_scales():
    x,y,j = sample(8192)
    raw = wide.proposals(x,y,j)
    proposals = trial.proposals(x,y,j)
    assert set(proposals)==set(trial.CANDIDATES)
    assert torch.equal(proposals["safe_short"],short.protect(x,y,raw["linear"]))
    for k,t in proposals.items():
        if k.startswith("safe_"):
            assert trial.certify(x,y,t,k)==(512 if k=="safe_short" else 16)
    assert torch.equal(raw["linear"][:,0],raw["filtered"][:,0])
    assert torch.equal(raw["linear"][:,0],raw["hybrid"][:,0])
    torch.testing.assert_close(raw["stronger"][:,:2]-y[:,:2],2*(raw["linear"][:,:2]-y[:,:2]),atol=8.e-8,rtol=1.e-6)
    with pytest.raises(ValueError):
        trial.certify(x[...,:-1],y[...,:-1],y[...,:-1],"safe_linear")


def test_score_geometry_supports_four_complete_seconds():
    x,y,_ = sample(trial.LENGTH)
    assert trial.START%4096==trial.END%4096==0 and trial.END-trial.START==48*4096
    assert trial.DIAGNOSTIC_END-trial.START==4*44100
    err = y[...,trial.START:].double()
    refs = trial.metrics.power(trial.metrics.one_second(y[...,trial.START:trial.DIAGNOSTIC_END]))
    assert trial.details(err,refs).shape==(1,19)


@pytest.mark.parametrize("violation",["bass_high","bass_mid","bass_low","bass_interior","four_stems",
                                      "bass_absent","beats_short","artists"])
def test_wider_protection_needs_both_benchmarks_and_artifact_limits(violation):
    row = {k:dict(n=22,mean=.06,worst=0.,lower=.02) for k in
           (*trial.metrics.KINDS,*trial.metrics.ROLES,"four_stems","bass_high","bass_mid","bass_low","bass_interior")}
    row["vocals"]["mean"] = 0.
    name = "five_safe_stronger"
    table = {name:row,"five_safe_short":copy.deepcopy(row)}
    pair = dict(n=22,lower=.001)
    extra = {name:dict(against_short=dict(four_stems=pair))}
    assert trial.qualifies(table,extra,name,"five")
    if violation=="beats_short":
        pair["lower"] = 0.
    elif violation=="artists":
        pair["n"] = 15
    elif violation=="bass_absent":
        row[violation]["worst"] = -1.e-7
    else:
        row[violation]["mean"] = -.12
    assert not trial.qualifies(table,extra,name,"five")
