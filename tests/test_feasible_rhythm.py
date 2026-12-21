"""Synthetic CPU waveform and scheduling checks without fitting or updating weights."""
import json

import pytest
import torch

from stemgenrt import feasible_rhythm as net, feasible_rhythm_data as data, rhythm_sum as rules
from stemgenrt import feasible_rhythm_evaluation as trial, feasible_rhythm_export as export
from stemgenrt import feasible_rhythm_training as training, pair_protection as safety


def signals(hops,seed=901):
    g = torch.Generator().manual_seed(seed)
    mix = torch.randn(1,2,hops*128,generator=g)
    stems = rules.pack(mix,*torch.randn(3,1,2,hops*128,generator=g))
    memory = torch.randn(1,hops,sum(net.MEMORY),generator=g)
    return mix,stems,memory


def probe():
    model = net.Guide().eval().requires_grad_(False)
    g = torch.Generator().manual_seed(812)
    model.net[-1].weight.copy_(torch.randn(model.net[-1].weight.shape,generator=g)*.25)
    return model


def test_initial_identity_and_previous_hop_interpolation():
    mix,y,h = signals(24)
    model = net.Guide().eval().requires_grad_(False)
    assert torch.equal(net.render(mix,y,h,model),y)
    model = probe()
    x,basis = net.features(mix,y,h),net.carriers(y)
    expected = model(x,basis)
    assert expected.count_nonzero()
    torch.testing.assert_close(model(x[:,7:],basis[...,7*128:])[...,128:],expected[...,8*128:],
                               atol=1.e-6,rtol=1.e-5)
    one = net.Step(model)
    state = one.initial()
    pieces = []
    for m,s,f in zip(mix.split(128,-1),y.split(128,-1),h.split(1,1),strict=True):
        result,*state = one(m,s,f,*state)
        pieces.append(result)
    torch.testing.assert_close(torch.cat(pieces,-1),expected,atol=3.e-6,rtol=1.e-5)
    with pytest.raises(ValueError):
        net.render(mix,y,h[:,:-1],model)


@pytest.mark.parametrize("n",[1,8,43,127,128])
def test_physical_host_step_uses_only_valid_samples(n):
    mix,y,h = signals(1)
    step = net.Step(probe())
    changes,*_ = step(mix,y,h,*step.initial())
    result = net.finish_hop(mix,y,changes,n)
    mix[...,n:] = y[...,n:] = changes[...,n:] = float("nan")
    assert torch.equal(result,net.finish_hop(mix,y,changes,n))
    x,z = mix[...,:n],y[...,:n]
    assert torch.equal(result[:,2],z[:,2])
    assert torch.equal(result[:,3],x-((result[:,0]+result[:,1])+result[:,2]))
    assert torch.equal(result[...,[0,-1]],z[...,[0,-1]])
    assert safety.inward(result,z,x[:,None]).all()
    with pytest.raises(ValueError):
        net.finish_hop(mix,y,changes,0)


def test_four_targets_and_matched_budget():
    x,b,_ = signals(6)
    _,j,_ = signals(6,125)
    _,r,_ = signals(6,426)
    heads = net.paired_heads("cpu")
    assert tuple(heads)==export.OPTIONS==net.ARMS
    assert all(m.specification()["parameters"]==43152 for m in heads.values())
    for params in zip(*(a.parameters() for a in heads.values()),strict=True):
        assert all(torch.equal(t,params[0]) for t in params)
        assert len({t.data_ptr() for t in params})==4
    changes = data.labels(x,b,r,j)
    assert tuple(changes)==net.ARMS
    d,e = (.5*(r[:,:2]+b[:,:2])).unbind(1)
    for k,proposal in (("direct",rules.pack(x,d,e,b[:,2])),("joint",data.teacher_change(x,b,j))):
        assert torch.equal(changes[k],proposal[:,:2]-b[:,:2])
        projected = safety.protect(x,b,proposal)
        assert torch.equal(changes["feasible_"+k],projected[:,:2]-b[:,:2])


def test_schedules_reject_leakage_and_keep_artists_separate():
    tracks = [dict(id=str(k), artist="x"+str(k), frames=6000000) for k in range(8)]
    rows = data.schedule(tracks, {"z"}, {"1":[(0,3000000)]})
    assert rows == data.schedule(list(reversed(tracks)), {"z"}, {"1":[(0,3000000)]})
    assert len(rows) == 8*data.COPIES
    assert all(x["offset"] >= 3000000 for x in rows if x["id"] == "1")
    for i, row in enumerate(rows):
        assert all(other["id"] != row["id"] or abs(other["offset"]-row["offset"]) >= data.LENGTH
                   for other in rows[:i])
    order = data.order(rows)
    assert order == data.order(rows)
    assert all(rows[a]["artist"] != rows[b]["artist"] for a,b in order)
    assert sorted(i for batch in order for i in batch) == sorted(list(range(len(rows)))*data.PASSES)
    with pytest.raises(ValueError):
        data.schedule(tracks, {"x2"}, {})
    with pytest.raises(ValueError):
        data.order([rows[0], rows[1]])


def test_cpu_fitting_forbidden_and_natural_control_objective():
    with pytest.raises(RuntimeError,match="one CUDA"):
        training.Training("cpu")
    ref = torch.ones(4,2,2,data.SCORED)
    dry = ref[:,0]
    assert training.objective(ref,ref,dry)==0
    error = ref.clone()
    error[::2] = 0
    control = ref - error
    assert training.objective(error,ref,dry)==4*training.objective(control,ref,dry)
    with pytest.raises(ValueError):
        training.objective(ref[:1],ref[:1],dry[:1])


def test_decision_requires_positive_teacher_and_each_guard():
    t = {k:dict(mean=.08,worst=0.,lower=.001,n=18) for k in (*data.KINDS,*data.ROLES,"four_stems")}
    t["vocals"] = dict(mean=0.)
    tables = {panel:{a:{k:v.copy() for k,v in t.items()} for a in trial.PREDICTIONS[1:]}
              for panel in ("studio","commercial")}
    assert all(trial.decision(tables)[2].values())
    tables["studio"]["safe_joint"]["other_absent"]["worst"] = -1.e-8
    assert not trial.decision(tables)[2]["safe_joint"]
    tables["commercial"]["safe_teacher"]["four_stems"]["mean"] = .161
    assert not any(trial.decision(tables)[2].values())
    tables["commercial"]["safe_teacher"]["four_stems"]["mean"] = -.001
    assert not any(trial.decision(tables)[2].values())


def test_final_scored_hop_ends_before_unused_audio():
    assert trial.END-trial.START==2*rules.SR and trial.START%128==0 and trial.END%128==8
    mix,y,h = signals(trial.LENGTH//128)
    m = probe()
    predictions = dict(trial.candidates(mix,y,h,{k:m for k in net.ARMS},y))
    assert set(predictions)==set(trial.PREDICTIONS)
    for k in trial.PROTECTED:
        assert trial.certify(mix[...,:trial.END],predictions["three"],predictions[k])==9592
    assert torch.equal(predictions["safe_teacher"],predictions["three"])


def test_export_streaming_state_metadata_and_reset(tmp_path):
    import numpy as np
    import onnxruntime as ort
    model = probe()
    path = tmp_path/"guide.onnx"
    assert len(export.graph(model,path,{"fixture":True}))==64
    with pytest.raises(ValueError):
        export.graph(model,path,{})
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path),opt,providers=["CPUExecutionProvider"])
    meta = json.loads(session.get_modelmeta().custom_metadata_map["stemgenrt.rhythm"])
    assert meta["required_host"]=="stemgenrt.feasible_rhythm.finish_hop"
    step = net.Step(model)
    first = None
    for _ in range(2):
        reference = step.initial()
        carried = [v.numpy() for v in reference]
        m,y,h = signals(5)
        for i,x in enumerate(zip(m.split(128,-1),y.split(128,-1),h.split(1,1),strict=True)):
            outputs = session.run(None,{v.name:a for v,a in zip(
                session.get_inputs(),[r.numpy() for r in x]+carried,strict=True)})
            expected = step(*x,*reference)
            for left,right in zip(outputs,expected,strict=True):
                np.testing.assert_allclose(left,right.numpy(),rtol=1.e-5,atol=3.e-6)
            if i==0:
                if first is not None:
                    np.testing.assert_array_equal(outputs[0],first)
                first = outputs[0]
            reference = expected[1:]
            carried = outputs[1:]
