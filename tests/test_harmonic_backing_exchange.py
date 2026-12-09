import math

import torch

from stemgenrt import harmonic_backing_exchange as study


def test_pitch_class_has_the_same_peak_across_octaves_and_respects_silence():
    t=torch.arange(65536,dtype=torch.float64)/44100
    tone=lambda f:torch.sin(2*math.pi*f*t).expand(2,-1)
    a,b,c=(study.pitch_class(tone(f)) for f in (440,880,523.251))
    assert a.argmax().item()==b.argmax().item()==9 and c.argmax().item()==0
    assert torch.dot(a,b)>.92 and torch.dot(a,b)>torch.dot(a,c)
    torch.testing.assert_close(a.square().sum(),a.new_tensor(1.))
    assert not study.pitch_class(torch.zeros_like(tone(440))).any()


def test_swap_gains_equal_the_direct_change_and_exclude_both_self_pairings():
    scores=torch.tensor([[0.,3.,2.,4.],[.2,0.,.75,.4],[1.,.3,0.,.8],[2.,1.,.9,0.]],dtype=torch.float64)
    artists=torch.tensor([4,6,4,1])
    assigned=torch.tensor([1,0,3,2])
    gains=study.swap_gains(scores,artists,assigned)
    current=scores[torch.arange(4),assigned].sum()
    for i in range(4):
        for j in range(4):
            copy=assigned.clone()
            copy[[i,j]]=copy[[j,i]]
            if i>=j or (artists[copy]==artists).any():
                assert gains[i,j].isneginf()
            else:
                torch.testing.assert_close(gains[i,j],scores[torch.arange(4),copy].sum()-current)
