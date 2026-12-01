import json

import numpy as np
import pytest
import torch

from stemgenrt import checkpoint, vocal_polarity as polarity
from stemgenrt.banded import BandSeparator


@pytest.mark.parametrize("feature_n_fft", [1024, 4096])
def test_encoder_columns_and_carried_polarity(feature_n_fft):
    torch.manual_seed(19)
    parent = BandSeparator(sources=("vocals",), band_width=16, global_width=16, layers=1,
                           feature_n_fft=feature_n_fft).eval()
    original = checkpoint.state_sha256(parent.state_dict())
    assert checkpoint.state_sha256(polarity.fold(parent, 0.).state_dict()) == original
    exact = polarity.fold(parent, 1.)
    partial = polarity.fold(parent, .25)
    untouched = {k for k in parent.state_dict() if not (k.startswith("backbone.encoders.") and k.endswith(".weight"))}
    assert all(torch.equal(parent.state_dict()[k], exact.state_dict()[k]) for k in untouched)
    for src, dest, midway in zip(parent.backbone.encoders, exact.backbone.encoders, partial.backbone.encoders, strict=True):
        base, removed, attenuated = [layer.weight.reshape(*layer.weight.shape[:-1], -1, 3) for layer in (src, dest, midway)]
        assert torch.count_nonzero(removed[..., :2]) == 0
        assert torch.equal(attenuated[..., :2], .75 * base[..., :2])
        assert torch.equal(removed[..., 2], base[..., 2])
    rng = torch.Generator().manual_seed(21)
    left = right = None
    with torch.inference_mode():
        for frames in (128, 2048, 3968, 128):
            x = .15 * torch.randn(1, 2, frames, generator=rng)
            a, b = exact.render(x, left), exact.render(-x, right)
            torch.testing.assert_close(a.deployed, -b.deployed, rtol=1e-5, atol=1e-8)
            left, right = a.state, b.state
            for name in left._fields:
                expected = getattr(right, name)
                if name in ("audio_history", "spectral_numerator_tail"):
                    expected = -expected
                torch.testing.assert_close(getattr(left, name), expected, rtol=1e-5, atol=1e-6)
    assert checkpoint.state_sha256(parent.state_dict()) == original


def test_artist_fit_and_authenticated_export(tmp_path):
    rows = [{"root": name, "active":[1,1,1]} for name in ("a","b") for _ in range(8)]
    def effects(row, role, base):
        strength = next(x for x in polarity.STRENGTHS if polarity.label(x) == role)
        return np.array([strength, strength, 0., -1. if strength > .5 else 0., 0., 0., 0., 0., 0.])
    selected, curve = polarity.choose(rows, {"a","b"}, effects)
    assert selected == .5 and [r["eligible"] for r in curve] == [True,True,True,False,False]
    zeros = lambda *args: np.zeros(9)
    assert polarity.choose(rows, {"a","b"}, zeros)[0] == 0.
    with pytest.raises(ValueError, match="eight"):
        polarity.choose(rows[1:], {"a","b"}, effects)
    parent = BandSeparator(band_width=16, global_width=16, layers=1)
    peers = {"vocals":checkpoint.state_sha256(parent.state_dict()), "drums":"b"*64, "bass":"c"*64}
    fits = {arm:{"strength":s,"state_sha256":checkpoint.state_sha256(polarity.fold(parent,s).state_dict())}
            for arm,s in (("fitted",selected),("exact",1.))}
    f = tmp_path / "endpoint.json"
    f.write_text(json.dumps({"schema":polarity.SCHEMA,"plan_sha256":"f"*64,"peers":peers,"arms":fits}))
    digest = checkpoint.file_sha256(f)
    model = polarity.deploy(parent, peers, f, digest, "fitted")
    assert checkpoint.state_sha256(model.state_dict()) == fits["fitted"]["state_sha256"]
    assert model.provenance["vocal_polarity_encoder"]["strength"] == selected
    with pytest.raises(ValueError, match="original"):
        polarity.deploy(parent, peers | {"bass":"d"*64}, f, digest, "fitted")
