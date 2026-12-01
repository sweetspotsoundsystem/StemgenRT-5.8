import copy

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from stemgenrt import checkpoint, vocal_mask_calibration as cal
from stemgenrt.banded import BandSeparator


def model():
    return BandSeparator(sources=("vocals",), band_width=16, global_width=16, layers=1).eval()


def test_parameter_midpoint_preserves_buffers_and_both_input_states():
    a = model()
    b = copy.deepcopy(a)
    with torch.no_grad():
        next(b.parameters()).add_(.03125)
    original = [checkpoint.state_sha256(m.state_dict()) for m in (a,b)]
    combined = cal.midpoint({"original":a, "repeat":b})
    for actual, left, right in zip(combined.parameters(), a.parameters(), b.parameters(), strict=True):
        torch.testing.assert_close(actual, ((left.double()+right.double())*.5).float(), atol=0, rtol=0)
    assert original == [checkpoint.state_sha256(m.state_dict()) for m in (a,b)]
    with torch.no_grad():
        b.analysis_window[0].add_(1.)
    with pytest.raises(ValueError, match="buffers"):
        cal.midpoint({"original":a, "repeat":b})


def test_bandwise_fold_matches_complete_waveform_basis_and_streaming_flush():
    torch.manual_seed(921)
    parent = model()
    audio = torch.randn(2, 2, 128*21)*.1
    audio[0,0,127] = .9
    warm = 128*5
    coef = np.random.default_rng(51).uniform(-1,1,size=(8,3))*np.asarray(cal.LIMITS)
    base, basis = cal.waveform_basis(parent,audio,warm)
    fitted = cal.fold(parent,coef)
    with torch.inference_mode():
        expected = base + torch.einsum("d,bdct->bct", basis.new_tensor(coef.ravel()), basis)
        state = None; chunks = []
        for hop in F.pad(audio,(0,128)).split(128,dim=-1):
            output = fitted.render(hop,state);state = output.state
            chunks.append(output.deployed[:,0])
        actual = torch.cat(chunks,dim=-1)[..., warm+128:]
        torch.testing.assert_close(actual,expected,rtol=4e-5,atol=1e-6)
        torch.testing.assert_close(basis[:,2::3].sum(1),audio[...,warm:],rtol=3e-5,atol=1e-6)
    assert len(state) == len(parent.initial_state(2)) == 4
    assert checkpoint.state_sha256(cal.fold(parent,np.zeros((8,3))).state_dict()) == checkpoint.state_sha256(parent.state_dict())
    with pytest.raises(ValueError,match="coefficients"):
        cal.fold(parent, np.full((8,3),np.nan))


def test_true_residual_target_changes_fitted_direction_with_identical_regularization():
    dim = cal.DIM
    moment = np.zeros((6,dim+1,dim+1))
    moment[:, :-1, :-1] = np.eye(dim)
    moment[:, -1, -1] = 1
    moment[:, 0, -1] = [.10,-.27,.10,0,0,0]
    moment[:, -1, 0] = moment[:, 0, -1]
    rows = [{"root":root,"moments":moment,"input_power":np.ones(6)}
            for root in ("a","b") for _ in range(8)]
    vocal, joint = (cal.solve(rows,role) for role in cal.ARMS)
    assert vocal["coefficients"][0][0] > 0 > joint["coefficients"][0][0]
    assert all(r["fit_curve"][0]["eligible"] and r["fit_curve"][0]["objective"]==0 for r in (vocal,joint))
    with pytest.raises(ValueError, match="eight active"):
        cal.solve(rows[1:], "joint_fit")
