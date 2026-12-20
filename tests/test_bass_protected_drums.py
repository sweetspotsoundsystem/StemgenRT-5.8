import pytest
import torch
from stemgenrt import bass_protected_drums as model


def test_projection_silence_sign_and_causal_chunk_state():
    gen=torch.Generator().manual_seed(43)
    bass=torch.randn(1,2,128*73,generator=gen)*.2
    drums=.5*bass
    full,_=model.projection(bass,drums)
    pieces=[];state=None
    for a,b in ((0,128*3),(128*3,128*21),(128*21,128*59),(128*59,bass.shape[-1])):
        part,state=model.projection(bass[...,a:b],drums[...,a:b],state);pieces.append(part)
    torch.testing.assert_close(torch.cat(pieces,-1),full,rtol=2e-5,atol=2e-6)
    assert not full[...,:128].count_nonzero()
    assert (full[...,128*40:]-.5*bass[...,128*40:]).square().mean().sqrt()<.001
    assert not model.projection(bass,-.5*bass)[0].count_nonzero()
    assert not model.projection(torch.zeros_like(bass),drums)[0].count_nonzero()


def test_zero_strength_is_the_registered_incumbent():
    x=torch.rand(1,2,129);teacher=x*.8
    assert model.estimate(None,x,x,x,x[:,0],teacher,x,0,.53,"cpu") is teacher
    with pytest.raises(ValueError):model.estimate(None,x,x,x,x[:,0],teacher,x,1.1,.53,"cpu")
