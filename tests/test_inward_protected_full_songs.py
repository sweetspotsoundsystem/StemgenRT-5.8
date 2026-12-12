import numpy as np
import pytest
import torch
from types import SimpleNamespace
from stemgenrt import inward_protected_full_songs as full


def test_rounding_margin_and_legacy_control_share_four_calls_and_all_physical_inputs():
    w=np.random.default_rng(145).normal(0,.05,(2,1075)).astype(np.float32);seen=[]
    def render(x):
        seen.append(x.shape[-1]);d=.25*x;b=.15*x;v=.45*x
        return np.stack((d,b,v,x-((d+b)+v)))
    one,release,reverse=full.members(w,render)
    assert seen==[1075,1118,1160,1075]
    data={k:torch.from_numpy(one[i]) for i,k in enumerate(full.pilot.ROLES)};data["mixture"]=torch.from_numpy(w)
    assert full.BLOCK == 32768 and set(full.ARMS) == {"original","released","raw","legacy","inward"}
    for k in full.pilot.KINDS:
        dry,refs=full.physical(data,k)
        assert len(refs)==4 and dry.shape==(2,1075)
        if k == "natural":
            assert torch.equal(dry, data["mixture"]) and all(ref is not None for ref in refs)
        else:
            role, mode = k.split("_")
            for stem, target in zip(full.pilot.ROLES, refs, strict=True):
                expected = (stem == role) == (mode == "solo")
                assert (target is not None) == expected
            assert torch.equal(dry, data[role] if mode == "solo" else data["mixture"] - data[role])
    with pytest.raises(ValueError,match="CUDA"):
        next(full.slices(w,one,release,reverse,torch.zeros(3,3)))


def test_resume_keeps_completed_physical_inputs(tmp_path, monkeypatch):
    calls = []
    stop_once = [True]
    interrupt_at = full.pilot.KINDS[3]

    def measure(kind, truth, renderer, weights):
        if kind == interrupt_at and stop_once.pop():
            raise InterruptedError("End of this scoring session")
        calls.append(kind)
        return {"kind":kind, "exact_residual":True}

    monkeypatch.setattr(full, "material", lambda *args: {})
    monkeypatch.setattr(full, "physical", lambda audio, kind: (kind, None))
    monkeypatch.setattr(full, "measure", measure)
    plan = {"reverse_endpoint":{"sha256":"frozen"}, "stop_files":[]}
    args = (plan, "studio", 0, {"artist":"fixture"}, "plan", tmp_path, SimpleNamespace(render=None), None)
    with pytest.raises(InterruptedError):
        full.score_recording(*args)
    partial = tmp_path/"partial/studio/000.json"
    assert set(full.read(partial)["views"]) == set(full.pilot.KINDS[:3])
    stop_once.append(False)
    assert full.score_recording(*args)
    assert calls == list(full.pilot.KINDS)
    assert not partial.exists()
    assert not full.score_recording(*args)
    assert calls == list(full.pilot.KINDS)
