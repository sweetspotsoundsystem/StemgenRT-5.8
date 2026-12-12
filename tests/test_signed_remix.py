"""Synthetic checks for the signed re-separation diagnostic. No data, fitting or updates."""
import pytest
import torch

from stemgenrt import signed_remix as system


def synthetic(n=2091):
    return torch.randn(2, n, generator=torch.Generator().manual_seed(543))


def render(x):
    d = x * .45 + .01 * torch.tanh(x)
    b = x * .20 - .015 * torch.cos(x)
    v = torch.stack((x[1],x[0])) * .12
    return torch.stack((d,b,v,x-((d+b)+v)))


def test_code_is_orthogonal_and_covers_all_three_divisions():
    codes = torch.tensor(((1,1,1,1), *system.SIGNS))
    assert torch.equal(codes @ codes.T, 4*torch.eye(4))
    assert torch.equal(codes[1:].sum(1), torch.zeros(3))


def test_polarity_cancels_even_response():
    x = synthetic()
    odd = system.two_polarities(x, render)
    assert torch.equal(odd, -system.two_polarities(-x, render))
    torch.testing.assert_close(odd[1], .2*x.double(), atol=1e-7, rtol=1.e-6)


def test_exact_estimates_are_fixed_points():
    # Orthogonal synthetic stems with disjoint time support.
    raw = torch.zeros(2, 2000)
    raw[0, ::4] = .25
    raw[1, 1::4] = .5
    raw[0, 2::4] = .75
    raw[1, 3::4] = -.25
    def fixed(x):
        y = torch.zeros(4, *x.shape)
        for i in range(4):
            y[i,:,i::4] = x[:,i::4]
        return y
    y = fixed(raw)
    result = system.recode(raw, y, fixed)
    assert torch.equal(result, y.double().expand_as(result))
    assert all(torch.equal(v,y) for v in system.proposals(raw,y,y.double(),result).values())


def test_change_common_to_all_sources_is_removed():
    x = synthetic()
    y = render(x)
    null = x.double().expand_as(y)
    assert torch.equal(system.candidate(x,y,null), y)


def test_rhythm_input_preserves_original_remainder():
    x = synthetic()
    y = render(x)
    seen = []
    def keep(w):
        seen.append(w)
        return render(w)
    system.recode(x,y,keep,system.SIGNS[:1])
    assert len(seen)==2 and torch.equal(seen[0],-seen[1])
    assert torch.equal(seen[0], (x.double()-2.*(y[2].double()+y[3])).float())


@pytest.mark.parametrize("key,count", zip(system.METHODS,(4,6,10,10,9)))
def test_exact_number_of_passes_and_same_outputs_as_the_study(key,count):
    x = synthetic()
    single,parent = system.baseline(x, render)
    proposals = system.proposals(x,parent,system.two_polarities(x,render,single),
                                  system.recode(x,parent,render))
    expected, report = system.protect(x,parent,proposals[key])
    calls = []
    def count_call(wave):
        calls.append(wave.shape[-1])
        return render(wave)
    actual, details = system.separate(x,count_call,key)
    assert calls[:3] == [2091,2091+43,2091+85] and len(calls)==count
    assert torch.equal(expected,actual) and report==details
    assert details["blocks"]==3 and details["violations"]==0 and details["source_inequalities"]==24
    system.require_stems(x,actual)
    for start in range(0,x.size(-1),system.BLOCK):
        s = slice(start,start+system.BLOCK)
        for shift in (0., x[...,s].double()):
            assert ((actual[...,s].double()-shift).square().sum((-1,-2)) <=
                    (parent[...,s].double()-shift).square().sum((-1,-2))).all()


def test_renderer_is_checked_and_invalid_method_cannot_start():
    x = synthetic()
    with pytest.raises(ValueError,match="Unknown"):
        system.separate(x,None,"reference")
    with pytest.raises(ValueError,match="residual"):
        system.two_polarities(x,lambda w:torch.zeros(4,*w.shape))
    with pytest.raises(ValueError,match="bipartitions"):
        system.recode(x,render(x),render,((1,1,1,1),))


@pytest.mark.parametrize("n", [1,128,1024,2049])
def test_silent_input_remains_exactly_zero(n):
    x = torch.zeros(2,n)
    y, proof = system.separate(x, lambda w: w.new_zeros(4,*w.shape))
    assert not y.count_nonzero() and proof["changed_blocks"]==0

def test_target_labels_cannot_affect_the_proposal_or_comparison(monkeypatch):
    from stemgenrt import signed_remix_evaluation as study
    x = synthetic(2048)
    monkeypatch.setattr(study, "PROOF", 16)
    for key,value in (("START",0),("END",2048)):
        monkeypatch.setattr(study.grid,key,value)
    def trial(y):
        inputs = []
        def calls(wave):
            inputs.append(wave)
            return render(wave)
        row = study.measure(x,y,calls)
        assert len(inputs)==16
        return inputs,row
    a,first = trial(render(x))
    b,second = trial(torch.zeros(4,*x.shape))
    assert all(torch.equal(i,j) for i,j in zip(a[:10],b[:10],strict=True))
    assert any(not torch.equal(i,j) for i,j in zip(a[10:],b[10:],strict=True))
    for k in study.KEYS:
        if not k.endswith("reference"):
            assert first["output_sha256"][k]==second["output_sha256"][k]
    assert first["target"]!=second["target"]


def test_effect_omits_inactive_material():
    from stemgenrt import signed_remix_evaluation as study
    row = {"target":[1,0,1,1],"mix":3.,"errors":{"better":[.1]*4,"base":[1.]*4}}
    result = study.effect(row,"better","base")
    assert result["bass"] is None and result["four_stems"] is None
    assert result["vocals"]==pytest.approx(10., abs=1.e-5)


def test_pilot_requires_both_catalogues_and_the_matched_control():
    from stemgenrt import signed_remix_evaluation as study
    values = dict(mean=.06,lower=.01,n=16)
    table = {"safe_coded_vs_parent":dict.fromkeys((*study.metrics.ROLES,"four_stems"),values.copy()),
             "safe_coded_vs_safe_polarity":{"four_stems":values.copy()}}
    assert not study.screen({"studio":table},"coded")
    both = {"studio":table,"commercial":table}
    assert study.screen(both,"coded")
    assert not study.screen(both,"reference")
    table["safe_coded_vs_safe_polarity"]["four_stems"]["lower"]=0.
    assert not study.screen(both,"coded")


def test_certification_rejects_unsafe_changes():
    from stemgenrt import signed_remix_evaluation as study
    x = synthetic(1024)
    base = render(x)
    bad = base.clone()
    bad[0] += 30.
    bad[3] = x - ((bad[0]+bad[1])+bad[2])
    with pytest.raises(ArithmeticError,match="inward"):
        study.certify(x,base,bad)
