import pytest
import torch

from stemgenrt import reciprocal_stems as model


def test_reciprocal_routing_and_closure():
    rng = torch.Generator().manual_seed(37)
    mixture, drums, bass, vocals, movement = torch.randn(5, 2, 2, 183, generator=rng)
    weights = torch.tensor([.75, .25])
    out = model.mix_stems(mixture, drums, bass, vocals, movement, weights)
    torch.testing.assert_close(out[:,0], drums + .75*movement)
    torch.testing.assert_close(out[:,1], bass - .25*movement)
    torch.testing.assert_close(out[:,2], vocals)
    torch.testing.assert_close(out[:,3], mixture - ((out[:,0]+out[:,1])+out[:,2]), rtol=0, atol=0)
    original = model.mix_stems(mixture, drums, bass, vocals, torch.zeros_like(movement), weights)
    torch.testing.assert_close(original[:,:3], torch.stack((drums,bass,vocals),1), rtol=0, atol=0)


def test_calibration_requires_gpu():
    with pytest.raises(ValueError, match="CUDA"):
        model.solve(torch.eye(2, dtype=torch.float64), torch.zeros(2, dtype=torch.float64))


def test_isolated_and_muted_drum_guards_use_matching_references():
    from stemgenrt import reciprocal_training as train

    media = {s: torch.full((2, 181), float(i+1)) for i,s in enumerate(("drums","bass","vocals","other"))}
    media["mixture"] = sum(media.values())
    mixtures, truth = train.views(media, True)
    torch.testing.assert_close(mixtures[3], media["drums"])
    torch.testing.assert_close(mixtures[4], media["mixture"]-media["drums"])
    torch.testing.assert_close(sum(truth.values()), mixtures)
    assert not truth["drums"][4].count_nonzero()
    assert not truth["bass"][3].count_nonzero()
