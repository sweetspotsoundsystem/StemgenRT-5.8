"""The synthetic tests call no optimizer and use no research weights."""
import pytest
import torch

from stemgenrt.banded import BandSeparator
from stemgenrt import vocal_gates as method, vocal_gate_data as data


def base():
    torch.manual_seed(47)
    return BandSeparator(band_width=16, global_width=32).eval().requires_grad_(False)


def example_model():
    parent = base()
    pair = method.matched(parent)
    with torch.no_grad():
        for gate in pair["paired"].layers:
            gate.left.normal_(0., .025)
            gate.shift.add_(-.07)
    return parent, pair


def test_controls_identical_and_independent_at_entry():
    parent = base()
    pair = method.matched(parent)
    for a,b in zip(pair["ordinary"].parameters(), pair["paired"].parameters(), strict=True):
        assert torch.equal(a,b) and a.data_ptr() != b.data_ptr()
    wave = torch.randn(1,2,128*6)
    a, h = pair["ordinary"](parent, wave)
    b, k = parent(wave)
    assert torch.equal(a,b)
    assert all(torch.equal(x,y) for x,y in zip(h,k,strict=True))


def test_only_six_update_gate_slices_may_change():
    parent, pair = example_model()
    before = {n:v.clone() for n,v in parent.state_dict().items()}
    updated = pair["paired"].fold(parent)
    assert not updated.training and not any(p.requires_grad for p in updated.parameters())
    changed = set()
    for k,v in updated.state_dict().items():
        assert torch.equal(before[k], parent.state_dict()[k])
        if not torch.equal(v,before[k]):
            changed.add(k)
            a, _, c = v.chunk(3)
            x, _, z = before[k].chunk(3)
            assert torch.equal(a,x) and torch.equal(c,z)
    assert changed == {f"backbone.local.{i}.{n}_l0" for i in range(2)
                       for n in ("weight_ih", "weight_hh", "bias_ih")}


def test_functional_gradients_and_physical_streaming_match_folded_weights():
    parent, pair = example_model()
    h = pair["paired"]
    y = torch.randn(2,2,128*10)
    with torch.no_grad():
        first, state = h(parent, y[...,:384])
    out, final = h(parent, y[...,384:], state)
    out.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm()>0 for p in h.parameters())
    assert all(p.grad is None for p in parent.parameters())
    folded = h.fold(parent)
    expected, hist = folded(y)
    torch.testing.assert_close(torch.cat((first,out),-1),expected,atol=3.e-6,rtol=1.e-5)
    for u,v in zip(final,hist,strict=True):
        torch.testing.assert_close(u,v,atol=3.e-6,rtol=1.e-5)
    original, _ = parent(y)
    reference, _ = base()(y)
    assert torch.equal(original,reference)


def test_refuse_joint_or_unfrozen_models():
    with pytest.raises(ValueError):
        method.LocalUpdate(BandSeparator())
    with pytest.raises(ValueError):
        method.LocalUpdate(BandSeparator(sources=("drums","bass","vocals","other")).eval().requires_grad_(False))


def test_state_layout_with_unequal_prefixes_and_independent_gradient_batches():
    from stemgenrt import vocal_gate_training as fit
    parent = base()
    first = parent.render(torch.randn(2,2,128*6)).state
    second = parent.render(torch.randn(2,2,128*6)).state
    batch = [fit.context(h) for h in (first, second)]
    observed = [{k:v.transpose(0,1) if k in ("local_hidden","global_hidden") else v
                 for k,v in h._asdict().items()} for h in batch]
    merged = fit.state_from_batch({k: torch.cat((x,observed[1][k])) for k,x in observed[0].items()})
    for i, block in enumerate(batch):
        local = block.local_hidden.view(2,4,20,16)
        assert torch.equal(local[:,0],local[:,2]) and not torch.equal(local[:,0], local[:,3])
        assert torch.equal(merged.local_hidden[:,i*80:(i+1)*80],block.local_hidden)
        assert torch.equal(merged.global_hidden[:,i*4:(i+1)*4],block.global_hidden)
    with pytest.raises(ValueError):
        fit.context(parent.initial_state(1))


def test_folded_tensors_cannot_change_the_reset_gate_or_any_global_weight():
    from stemgenrt import vocal_gate_training as fit
    parent, pair = example_model()
    current = pair["paired"]
    entries = current.weights(parent)
    folded = fit.apply_gates(parent, entries)
    assert all(torch.equal(u,v) for u,v in zip(folded.parameters(), current.fold(parent).parameters(), strict=True))
    with pytest.raises(ValueError):
        fit.apply_gates(parent, entries | {"backbone.global_memory.0.weight_ih_l0":torch.empty(3,4)})
    key = "backbone.local.0.weight_hh_l0"
    with pytest.raises(ValueError):
        fit.apply_gates(parent, entries | {key:entries[key]+.1})
    with pytest.raises(ValueError):
        fit.apply_gates(parent, entries | {key:entries[key]*float("nan")})


def test_no_cpu_fitting():
    from stemgenrt.vocal_gate_training import Training
    with pytest.raises(RuntimeError, match="CUDA"):
        Training("cpu", base())


def test_transition_gradients_only_for_active_pairs_and_only_in_scored_interval():
    from stemgenrt import vocal_gate_training as fit
    shape = (8,2,data.TRAIN_FRAMES)
    ref = {k:torch.randn(shape) for k in ("anchor", "dry", "truth")}
    ref["active"] = torch.tensor([1.,0.])
    x = torch.randn(shape).requires_grad_()
    a, = torch.autograd.grad(fit.objective("ordinary",x,ref), x)
    b, = torch.autograd.grad(fit.objective("paired",x,ref), x)
    assert torch.equal(a[[0,3,4,5,6,7]],b[[0,3,4,5,6,7]])
    assert not a[[1,2,5,6]].any()
    assert not b[1:3,:,:fit.EVENT.start].any() and not b[1:3,:,fit.EVENT.stop:].any()
    assert b[1,:,fit.EVENT].norm()>0 and b[2,:,fit.EVENT].norm()>0
    for arm in method.ARMS:
        assert torch.isfinite(fit.objective(arm,x*0.,{k:v*0. for k,v in ref.items()}))
    with pytest.raises(ValueError):
        fit.objective("later",x,ref)


def test_exact_edit_time_and_shared_context():
    from stemgenrt import vocal_gate_training as fit
    rng = torch.Generator().manual_seed(7)
    media = {k:torch.randn(2,data.LENGTH,generator=rng) for k in ("mixture","vocals","drums","bass","other")}
    media["mixture"] = sum(media[k] for k in ("vocals","drums","bass","other"))
    stop, _, other = data.example(media, "stop")
    quiet, ref, _ = data.example(media, "quiet")
    assert torch.equal(other,media["other"])
    assert torch.equal(stop[:,:data.PIVOT], quiet[:,:data.PIVOT])
    assert torch.equal(stop[:,:data.PIVOT], media["mixture"][:,:data.PIVOT])
    assert torch.equal(quiet[:,fit.SCORED][:,fit.EVENT], (stop+ref)[:,data.START:data.START+22050])
    assert data.START == fit.SCORED.start + fit.EVENT.start and fit.EVENT.stop <= data.TRAIN_FRAMES
    for k in data.TESTS:
        wave, voice, residual = data.example(media, k)
        assert wave.shape == voice.shape == residual.shape == (2, data.LENGTH)
    with pytest.raises(ValueError):
        data.example(media, "other")


def test_hash_enrollment_and_unbiased_batches_are_reproducible():
    item = dict(id="demo", frames=data.LENGTH*20)
    crops = data.candidates(item,{"demo":[[data.LENGTH,3*data.LENGTH]]},is_fit=True)
    starts = sorted(crops["offsets"])
    assert min(b-a for a,b in zip(starts,starts[1:])) >= data.LENGTH
    assert all(x+data.LENGTH<=data.LENGTH or x>=3*data.LENGTH for x in starts)
    rows = [dict(item=dict(id=str(j),artist="artist"+str(j)),
                 crops=[dict(offset=i,levels=True) for i in starts[:4]]) for j in range(6)]
    scheduled = data.schedule(rows)
    assert data.schedule(rows[::-1]) == scheduled
    sequence = data.order(scheduled)
    assert sequence == data.order(scheduled) and len(sequence) == 12*data.PASSES
    assert all(scheduled[a]["artist"]!=scheduled[b]["artist"] for a,b in sequence)
    for i in range(data.PASSES):
        assert sorted(t for pair in sequence[12*i:12*(i+1)] for t in pair)==list(range(24))
    with pytest.raises(ValueError):
        data.schedule(rows+rows)
    with pytest.raises(ValueError):
        data.candidates(dict(id="short", frames=22),{},is_fit=True)


def test_stop_is_eligible_despite_silent_reference_and_no_dry_is_ineligible():
    from stemgenrt import vocal_gate_evaluation as scoring
    example = {"dry":[2.,6.,0.], "truth":{"vocals":[0.,0.,0.]},
               "errors":{k:{"vocals":[v,v,0.]} for k,v in zip(scoring.BRANCHES,(4.,2.,1.))}}
    row = {"views":{"stop":example,"quiet":example}}
    assert scoring.effect(row,"stop","vocals","primary","paired","ordinary")==pytest.approx(3.0103, abs=1.e-5)
    for kind, section in [("stop","later"),("quiet","primary"),("natural","total")]:
        assert scoring.effect(row,kind,"vocals",section,"paired","base") is None


def test_any_serious_solo_loss_or_control_failure_blocks_the_lead():
    from stemgenrt import vocal_gate_evaluation as scoring
    t = {scoring.tag(*args):dict(mean=.83,n=19,lower=.11,worst=-.9) for args in scoring.measures()}
    assert all(scoring.decisions(t,t).values())
    other = {k:v.copy() for k,v in t.items()}
    other["stop_vocals_primary"]["mean"] = .24
    t["vocals_absent"]["worst"] = -1.01
    t["quiet_other_primary"]["mean"] = -.001
    decision = scoring.decisions(t, other)
    assert not decision["exceeds_control"] and not decision["physical"] and not decision["stable_continuation"]
    assert decision["less_spill"]
