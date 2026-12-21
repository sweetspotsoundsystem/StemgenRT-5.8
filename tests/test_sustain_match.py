import numpy as np
import pytest
import torch

from stemgenrt import stem_swap as swap, sustain_match as match, sustain_replication as study


def test_equal_reference_interventions_preserve_source_and_recover_leakage():
    warm = 4096
    t = torch.arange(32768) / 44100
    def wave(f, amplitude):
        return (amplitude * torch.sin(2*torch.pi*f*t)).repeat(2, 1)
    clips = []
    for f in (71, 97):
        d, b = wave(f+15, .16), wave(f, .10)
        clips.append(dict(drums=d, bass=b, mixture=d+b+wave(941,.07)))
    pair, masks = match.reference_pair(*clips, warm)
    assert 0 < pair["drum_gain"] < 1 and pair["bass_gain"] == 1
    waves, targets, _ = match.balanced_crossing(*clips, pair, warm)
    d, b = targets.unbind(1); y = torch.stack([d+.1*b,b+.2*d,torch.zeros_like(d),waves[...,warm:]-(d+.1*b)-(b+.2*d)],1)
    e, c = swap.statistics(y, waves, targets, warm, masks)
    assert abs(match.measured_gap(e)) < 1e-5 and max(c.values()) < 2e-6
    r = study.estimate([dict(crossings=[dict(energy=e)])], 19)
    assert r["means"][2] == pytest.approx(20*np.log10(2), abs=1e-4)
    assert match.reference_pair(clips[0], clips[0], warm)[0] is None


def test_matching_prioritizes_independent_passages_and_uses_level_gap_to_break_ties():
    c = {(0,1): 0., (0,2): 1., (1,3): 1., (2,3): 6.}
    got = match.disjoint_pairs({k:dict(natural_gap_db=v) for k,v in c.items()},4)
    assert got == ((0,2),(1,3))
    assert study.estimate([],1)["artists"] == 0
