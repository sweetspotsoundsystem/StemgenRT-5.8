"""Layout, numerical replay, conditions on timing and recovery. No experimental audio."""
from typing import NamedTuple
from types import SimpleNamespace
from dataclasses import replace

import numpy as np
import pytest
import torch

from stemgenrt import concurrent_origins as origins, cuda_block_replay as graphs
from stemgenrt import full_song_replay as replay, offline_replay_evaluation as trial
from stemgenrt import shared_block_protection as both
from stemgenrt.model import ModelOutput
from stemgenrt.peer_readout_training import save, read, sha


class State(NamedTuple):
    first: torch.Tensor
    second: torch.Tensor


def render(x):
    y = np.stack((x*.25,x*.15,x*.45))
    return np.vstack((y,(x-((y[0]+y[1])+y[2]))[None]))


def fixture(n=500):
    return np.random.default_rng(66).normal(size=(2,n)).astype(np.float32)


def test_captured_tensor_layout_retains_signed_zeros_and_scalar_shapes():
    assert not graphs.identical(torch.tensor(0.),torch.tensor(-0.))
    assert graphs.identical(torch.ones(()),torch.ones(()))
    assert not graphs.identical(torch.ones(1),torch.ones((1,1)))
    assert not graphs.identical(torch.ones(5),torch.ones(5,dtype=torch.float64))


@pytest.mark.parametrize("state_type",[State,tuple])
def test_staging_state_never_aliases_the_next_replay(state_type):
    a = torch.ones(4)
    state = (a,a[:2])
    if state_type!=tuple:
        state = State(*state)
    value = ModelOutput(a,a,a,a,a,state,a)
    copy = graphs.owning_output(value)
    graphs.compare(value,copy)
    assert type(copy.state)==state_type
    assert all(x.data_ptr()!=y.data_ptr() for x,y in zip(value.state,copy.state))
    b = copy.state[1].clone()
    copy.state[1].zero_()
    assert torch.equal(b,value.state[1])
    with pytest.raises(ArithmeticError,match="recurrent"):
        graphs.compare(value,copy)
    with pytest.raises(ArithmeticError,match="deployed"):
        graphs.compare(value,replace(value,deployed=a+1))


@pytest.mark.parametrize("n",[1,127,128,129,32768,32769,32901])
def test_orientation_order_and_double_precision_offset_arithmetic(n):
    dry = fixture(n)
    waves = origins.origins(dry)
    assert [a.shape[-1] for a in waves]==[n,n+43,n+85,n]
    np.testing.assert_array_equal(waves[3],dry[:,::-1])
    expected = replay.full.members(dry,render)
    observed = origins.combine(dry,waves,list(map(render,waves)))
    for a,b in zip(expected,observed,strict=True):
        assert a.tobytes()==b.tobytes()


def test_mixed_up_time_origins_cannot_enter_the_report():
    wave = fixture()
    rows = origins.origins(wave)
    answers = list(map(render,rows))
    with pytest.raises(ArithmeticError,match="Wrong requested origin"):
        origins.combine(wave,rows[::-1],answers)
    with pytest.raises(ValueError,match="Missing physical origin"):
        origins.combine(wave,rows,answers[:3])
    with pytest.raises(ValueError):
        origins.check_media([wave]*5)
    with pytest.raises(ValueError):
        origins.check_media([wave.astype(np.float64)])


@pytest.mark.parametrize("level",[0.,1.e-6,.1,1.])
def test_shared_pass_matches_both_prior_outputs_including_certificates(level):
    generator = torch.Generator().manual_seed(22)
    def make(shape):
        return torch.randn(*shape,generator=generator)
    x = (make((2,both.FRAMES+22))*level)[:,8:-14]
    def stems():
        d,b,v=make((3,*x.shape))*level
        return torch.stack((d,b,v,x-((d+b)+v)))
    a,b=stems(),stems()
    new,old,counts = both.guarded_outputs(*(both.reframe(t) for t in (x,a,b)))
    y,z,proof = both.eager_pair(x,a,b)
    assert both.identity(y,both.natural(new)) and both.identity(z,both.natural(old))
    keys=["certificate","legacy_certificate"]
    assert counts.tolist()==[[proof[k]["changed_blocks"],0] for k in keys]


def test_select_by_paired_speedup_and_skip_a_small_improvement():
    t = {name:[1.,10.,100.] for name in replay.SCHEDULES}
    t["four"]=[.9,9.,4.]
    assert replay.selection(t)[0] is None
    t["packed"]=[.5,7.,95.]
    pick,speed = replay.selection(t)
    assert pick=="packed" and speed[pick]==pytest.approx(10/7.)
    t["serial"]=[1.,float("nan"),1.]
    with pytest.raises(ValueError):
        replay.selection(t)


def test_any_waveform_or_error_difference_rejects_a_replay():
    x = dict(hashes={k:k for k in replay.ARMS},frames=32)
    replay.matching(x,dict(x))
    with pytest.raises(ArithmeticError,match="Waveform"):
        replay.matching(x | {"hashes":x["hashes"] | {"inward":"swapped"}},x)
    with pytest.raises(ArithmeticError,match="signal"):
        replay.matching(x | {"frames":31},x)


def test_no_upgrade_if_one_stream_misses_its_first_state_comparison():
    lane = {k:dict(replays=5,original=1,compared=2) for k in origins.ORDER}
    record = dict(lanes=[lane]*4,guard_partial=1,guard_replays=6)
    trial.check_counters("four",record)
    lane["donor"]["compared"]=1
    with pytest.raises(RuntimeError):
        trial.check_counters("four",record)


def test_rejects_partial_and_missing_stereo_proofs():
    row = dict(frames=1025,exact_residual=True,errors={k:[0.]*4 for k in replay.ARMS},
               hashes={k:[["a"*64]*2 for _ in range(4)] for k in replay.ARMS})
    for k in ("certificate","legacy_certificate"):
        row[k]=dict(blocks=2,changed_blocks=1,source_inequalities=16,violations=0)
    trial.check_stats(row,1025)
    row["certificate"]["blocks"]=1
    with pytest.raises(ArithmeticError):
        trial.check_stats(row,1025)


def test_missing_plan_or_changed_source_is_rejected(tmp_path):
    parent = dict(schema=trial.PARENT,assessments={},reverse_endpoint={},training_runtime={},seed=0,
                  source_bindings={},input_bindings={})
    f=tmp_path/"parent.json"
    save(f,parent)
    plan=parent | dict(schema=trial.SCHEMA,optimizer_updates=0,fit_device=None,workers=1,score_device="cuda",
                       stop_files=[],whole_song_schedule=dict(plan=str(f),sha256=sha(f)),
                       objective=dict(schedules=list(replay.SCHEDULES),replays=list(map(list,trial.REPLAYS)),
                                      probes=list(map(list,trial.PROBES))))
    target=tmp_path/"plan.json"
    save(target,plan)
    assert trial.validate(read(target),target,sha(target))==parent
    save(f,parent | {"schema":"unexpected"})
    with pytest.raises(ValueError):
        trial.validate(read(target),target,sha(target))


def test_wont_capture_unfrozen_model_or_process_a_non_cuda_measurement(monkeypatch):
    with pytest.raises(ValueError):
        graphs.CapturedChild(torch.nn.Linear(1,1),1)
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    with pytest.raises(RuntimeError):
        graphs.CapturedChild(torch.nn.Linear(1,1).eval().requires_grad_(False),1)
    with pytest.raises(RuntimeError):
        both.SharedProjection()
    with pytest.raises(ValueError):
        origins.Concurrent(SimpleNamespace())
    with pytest.raises(ValueError):
        replay.Engine(None,"unsupported")


def test_packing_does_not_mutate_the_original_buffers():
    model=torch.nn.GRU(5,4).eval().requires_grad_(False)
    packed=replay.packed_model(model)
    assert packed is not model and all(torch.equal(x,y) and x.data_ptr()!=y.data_ptr()
                                       for x,y in zip(model.parameters(),packed.parameters(),strict=True))
    with pytest.raises(ValueError):
        replay.packed_model(model.train())

def test_all_eight_prior_waveform_digests_are_required():
    import hashlib
    a = render(fixture())
    b = a*.75
    expected={k:[hashlib.sha256(np.ascontiguousarray(s)).hexdigest() for s in x]
              for k,x in (("original",a),("offset",b))}
    replay.check_baselines(a,b,expected)
    b[3,1,-1] += 1.e-6
    with pytest.raises(ArithmeticError,match="offset"):
        replay.check_baselines(a,b,expected)


def physical_result():
    result = dict(frames=1025,exact_residual=True,errors={k:[.1]*4 for k in replay.ARMS},
                  hashes={k:[["b"*64]*2 for _ in range(4)] for k in replay.ARMS},
                  mix_energy=100.,target_energy=[21.]*4)
    for k in ("certificate","legacy_certificate"):
        result[k]=dict(blocks=2,changed_blocks=1,source_inequalities=16,violations=0)
    base=dict(frames=1025,mix_energy=100.,signal=[21.]*4,errors={"original":[.1]*4,"offset":[.1]*4},
              waveform_sha256={"original":["a"*64]*4,"offset":["e"*64]*4})
    return result,base


def test_missing_or_isolated_source_regression_invalidates_recovery():
    from stemgenrt import continue_full_songs as resume
    row,base=physical_result()
    resume.check_view("bass_absent",row,base)
    row["errors"]["inward"][1]=.2
    with pytest.raises(ArithmeticError,match="Increased"):
        resume.check_view("bass_absent",row,base)
    row["mix_energy"]=3.
    with pytest.raises(ArithmeticError,match="natural"):
        resume.check_view("natural",row,base)


def test_interrupted_recording_preserves_prior_views_and_both_identities(tmp_path,monkeypatch):
    from stemgenrt import continue_full_songs as resume
    row,base=physical_result()
    song={"id":"sample"}
    p={"whole_song_schedule":{"sha256":"original-plan"},"reverse_endpoint":{"sha256":"weights"},
       "stop_files":[],"assessments":{"studio":{"songs":[song]}}}
    calls=[]
    def timed(wave,truth,weights,*,expected):
        calls.append(expected)
        if len(calls)==4:
            raise RuntimeError("Interruption")
        return row,.5
    actor=SimpleNamespace(source=None,timed=timed,key="four")
    monkeypatch.setattr(trial,"anchor",lambda *_:base)
    monkeypatch.setattr(trial.full,"material",lambda *_:None)
    monkeypatch.setattr(trial.full,"physical",lambda *_:(None,None))
    args=(p,"replay-plan","approval","studio",0,actor,None,tmp_path)
    with pytest.raises(RuntimeError,match="Interruption"):
        resume.recording(*args)
    partial=tmp_path/"partial/studio/000.json"
    assert len(read(partial)["views"])==3 and calls[0]==base["waveform_sha256"]
    assert not (tmp_path/"studio/000.json").exists()
    with pytest.raises(ValueError):
        resume.recording(p,"different",*args[2:])
    assert resume.recording(*args)
    final=tmp_path/"studio/000.json"
    assert len(calls)==10 and len(read(final)["views"])==9 and not partial.exists()
    assert read(final)["plan_sha256"]=="original-plan" and read(final)["execution_plan_sha256"]=="replay-plan"
    assert not resume.recording(*args)
    assert len(calls)==10
    saved=read(final)
    saved["verified_stereo"]=None
    save(final,saved)
    with pytest.raises(ValueError,match="waveform"):
        resume.recording(*args)


def test_replay_rejects_approval_from_a_different_result(tmp_path):
    from stemgenrt import continue_full_songs as resume
    proof = tmp_path/"checked.json"
    save(proof,dict(result_sha256="mismatch"))
    save(tmp_path/"result.json",{})
    with pytest.raises(ValueError,match="independent"):
        resume.approval({},None,tmp_path,proof,sha(proof))
