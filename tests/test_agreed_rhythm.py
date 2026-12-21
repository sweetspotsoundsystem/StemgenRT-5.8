"""Test prediction, host guards, evaluation and training boundaries without a CPU fit."""
import copy
import json

import pytest
import torch

from stemgenrt import agreed_rhythm as rule, agreed_rhythm_training as fitting
from stemgenrt import agreed_rhythm_export as deployment, agreed_rhythm_evaluation as evaluation
from stemgenrt import feasible_rhythm as net, feasible_rhythm_evaluation as original
from stemgenrt import feasible_rhythm_training as shared, feasible_rhythm_export as graph
from stemgenrt import smooth_rhythm, rhythm_sum, pair_protection, rhythm_measurements as scores


def fixture(n):
    rng = torch.Generator().manual_seed(3527)
    mix = torch.randn(2,2,n,generator=rng)
    base = rhythm_sum.pack(mix,*torch.randn(3,2,2,n,generator=rng))
    change = torch.randn(2,2,2,n,generator=rng)*.125
    return mix,base,change


@pytest.mark.parametrize("choice",["independent","supervised","box","labels","optimizer"])
def test_no_cpu_training_or_label_fit(choice):
    x,b,d = fixture(rule.BLOCK)
    term = torch.ones(3,dtype=torch.float64)
    actions = {
        "independent": lambda: shared.Training("cpu"),
        "supervised": lambda: rule.select(x,b,b,d),
        "box": lambda: rule.box(term,term,term,term,term),
        "labels": lambda: rule.labels(x,b,b,b,audit=[]),
        "optimizer": lambda: shared.Training("cpu",arms=rule.ARMS)
    }
    with pytest.raises(RuntimeError, match="CUDA"):
        actions[choice]()


def test_stereo_and_source_order():
    x,b,_ = fixture(3*rule.BLOCK)
    for t in (x,b):
        blocks = rule._blocks(t)
        assert blocks.shape == (*t.shape[:-2],3,2*rule.BLOCK)
        for i in range(3):
            one = t[...,i*rule.BLOCK:(i+1)*rule.BLOCK]
            assert torch.equal(blocks[...,i,:], one.flatten(-2).double())


def test_independent_equal_arms_and_legacy_default():
    torch.manual_seed(12)
    old = net.paired_heads("cpu")
    torch.manual_seed(12)
    new = net.paired_heads("cpu",arms=rule.ARMS)
    assert tuple(old)==net.ARMS and tuple(new)==deployment.OPTIONS==rule.ARMS
    assert original.DEFAULT.heads==net.ARMS and original.DEFAULT.artists==104
    assert original.DEFAULT.protect is pair_protection.protect
    assert evaluation.STUDY.heads==rule.ARMS and evaluation.STUDY.artists==102
    assert evaluation.STUDY.protect is smooth_rhythm.protect
    assert all(head.specification()["parameters"]==43152 for head in new.values())
    for param in zip(*(m.parameters() for m in [old["joint"],*new.values()]), strict=True):
        assert len(set(t.data_ptr() for t in param))==5
        assert all(torch.equal(t,param[0]) for t in param[1:])


@pytest.mark.parametrize("n",[1,2,8,43,96,127,128])
def test_full_and_partial_host_protect(n):
    x,b,d = fixture(128)
    y = rule.finish_hop(x,b,d,n)
    prefix = (x[...,:n],b[...,:n])
    expected = smooth_rhythm.protect(*prefix,net.propose(*prefix,d[...,:n]))
    assert torch.equal(y,expected)
    assert torch.equal(y[:,2],b[:,2,:,:n])
    if n<128:
        assert torch.equal(y[:,1],b[:,1,:,:n])
    assert torch.equal(y[:,3],x[...,:n]-((y[:,0]+y[:,1])+y[:,2]))
    assert torch.equal(y[...,[0,-1]],b[...,[0,n-1]])
    assert pair_protection.safe(y,prefix[1],prefix[0][:,None]).all()
    for v in (x,b,d):
        v[...,n:] = float("nan")
    assert torch.equal(y,rule.finish_hop(x,b,d,n))


@pytest.mark.parametrize("n",[0,129,-1,False,1.5])
def test_invalid_tail(n):
    with pytest.raises(ValueError):
        rule.finish_hop(*fixture(128),n)


def test_graph_records_mandatory_stage_and_no_training_inputs(tmp_path):
    onnx = pytest.importorskip("onnx")
    destination = tmp_path/"guide.onnx"
    head = net.Guide().eval().requires_grad_(False)
    deployment.graph(head,destination,{"arm":rule.PRIMARY})
    model = onnx.load(destination)
    meta = json.loads(next(p.value for p in model.metadata_props if p.key=="stemgenrt.rhythm"))
    assert meta["required_host"]==meta["specification"]["required_host_step"]=="stemgenrt.agreed_rhythm.finish_hop"
    assert meta["schema"]=="agreed-rhythm-proposal-v1"
    assert [x.name for x in model.graph.input]==["physical_mix","specialists","global_memory",*graph.NAMES]
    with pytest.raises(ValueError):
        deployment.graph(head,destination,{})


def passing_tables():
    base = {k:dict(mean=.06,n=19,lower=.01,worst=0.) for k in
            ("drums","bass","other","four_stems","bass_low","bass_high","bass_interior",*scores.KINDS[1:])}
    base["vocals"] = dict(mean=0.)
    table = {k:copy.deepcopy(base) for k in evaluation.STUDY.predictions[1:]}
    contrast = {k:{c:dict(n=19,lower=.005) for c in evaluation.CONTROLS} for k in evaluation.TESTS}
    return [{s:copy.deepcopy(x) for s in ("studio","commercial")} for x in (table,contrast)]


@pytest.mark.parametrize("blocker",["none","guard","bass_high","bass_low","bass_interior","safe_twice",
                                     "safe_joint","teacher","drums","vocals","few"])
def test_qualification_requires_both_domains_and_controls(blocker):
    tabs, paired = passing_tables()
    arm = "safe_split"
    sample = tabs["commercial"][arm]
    if blocker in evaluation.CONTROLS:
        paired["commercial"][arm][blocker]["lower"] = 0.
    elif blocker=="guard":
        sample["bass_absent"]["worst"] = -.01
    elif blocker=="few":
        sample["four_stems"]["n"] = 15
    elif blocker=="teacher":
        tabs["commercial"]["safe_teacher"]["four_stems"]["mean"] = .13
    elif blocker!="none":
        sample[blocker]["mean"] = -.101
    leads = evaluation.decision(tabs,paired)[-1]
    assert leads[arm] is (blocker=="none")
    assert set(leads)==set(evaluation.TESTS)


def test_one_runtime_initialization_before_device_checks_and_feature_extraction(monkeypatch):
    # Stop at the preparation boundary. No data reads, fit or optimizer on a CPU worker.
    order = []
    class FeaturesRequired(Exception):
        pass

    def configure(plan):
        assert plan=={"seed":42} and not order
        order.append("runtime")

    def solver():
        order.append("solver")

    def prepare(plan, *, example):
        assert plan=={"seed":42} and callable(example)
        order.append("features")
        raise FeaturesRequired

    monkeypatch.setattr(shared.rhythm_frozen,"configure_gpu",configure)
    monkeypatch.setattr(fitting,"check_solver",solver)
    monkeypatch.setattr(shared,"prepare",prepare)
    with pytest.raises(FeaturesRequired):
        fitting.train({"seed":42}, "plan", None)
    assert order==["runtime","solver","features"]
