"""State and audio invariants without training or evaluating any separation network."""
from collections import namedtuple

import pytest
import torch

from stemgenrt import recurrent_history as method
from stemgenrt import recurrent_history_data as cfg
from stemgenrt import recurrent_history_evaluation as evaluation


def example():
    g = torch.Generator().manual_seed(3101)
    stems = {name:torch.randn(2, cfg.LENGTH, generator=g) for name in (*cfg.TARGETS, "other")}
    return stems | {"mixture":sum(stems.values())}


def test_identical_continuations_include_the_physical_mix_residual():
    mix = example()
    mix["mixture"] += .011
    for name in cfg.TARGETS:
        bed = mix["mixture"] - mix[name]
        for cond, gain in method.CONDITIONS.items():
            (a,b), truth = method.inputs(mix, name, cond)
            assert torch.equal(truth, gain * mix[name])
            assert torch.equal(a[..., cfg.CUT:], b[..., cfg.CUT:])
            assert torch.equal(a[0, :, cfg.CUT:], (bed+truth)[:, cfg.CUT:])
            assert torch.equal(b[0, :, :cfg.CUT-cfg.CROSSFADE], mix["mixture"][:, :cfg.CUT-cfg.CROSSFADE])
            assert torch.equal(a[..., cfg.SWAP-3968:], b[..., cfg.SWAP-3968:])
            assert not torch.equal(a, b)
    assert cfg.ORIGIN + cfg.WINDOWS[-1][1] + cfg.HOP <= cfg.LENGTH
    assert cfg.LENGTH % cfg.HOP == cfg.SWAP % cfg.HOP == 0


def test_swap_preserves_tails_and_checks_explicit_history():
    state = namedtuple("state","audio_history local_hidden global_hidden spectral_tail wave_tail")
    a = state(torch.zeros(4), 10, 20, 30, 40)
    b = state(a.audio_history.clone(), 11, 21, 31, 41)
    mapped = method.states(a,b)
    assert mapped["10"][1:] == (11,20,30,40)
    assert mapped["01"][1:] == (10,21,30,40)
    assert mapped["transplant"][1:] == (10,20,31,41)
    assert mapped["11"] is mapped["repeat"] is b
    with pytest.raises(ValueError):
        method.states(a,b._replace(audio_history=torch.ones(4)))


def test_symmetric_allocation_of_recurrent_effects():
    levels = {"00":1., "10":2., "01":2., "11":10.}
    row = dict(energy=[1.]*3, change_from_absent={"11":[.1]*3},
               errors={k:{"drums":[v]*3} for k,v in levels.items()})
    x = evaluation.effects(row,"drums","drums",(0,1))
    assert x["total"] == pytest.approx(10., abs=1.e-6)
    assert x["local"] == pytest.approx(5., abs=1.e-6)
    assert x["global_state"] == pytest.approx(5., abs=1.e-6)
    assert x["erase_local"] == pytest.approx(6.9897, abs=1.e-4)
    assert x["state_change_db"] == pytest.approx(-10., abs=1.e-6)


def test_source_selection_requires_audible_continuation_and_disjoint_history():
    audio = example()
    assert cfg.active(audio,"bass")
    audio["bass"][:, cfg.ORIGIN:] = 0.
    assert cfg.active(audio,"bass") is None
    songs = [dict(id="song", artist="artist", frames=1100000)]
    marked = {"song":[(0, 327680)]}
    choices = cfg.addresses(songs, marked)
    assert choices == cfg.addresses(songs, marked) and len(choices)==1
    assert min(choices[0]["offsets"]) >= 327680
    assert cfg.addresses(songs, {"song":[(0,1100000)]}) == []
