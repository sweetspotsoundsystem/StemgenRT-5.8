import pytest
import torch
from torch import nn

from stemgenrt import bass_mask_pilot as paired, checkpoint
from stemgenrt import joint_teacher_training as train
from stemgenrt.banded import BandSeparator
from stemgenrt.specialist import SpecialistSeparator


def test_teacher_targets_and_supervised_auxiliary_gradient():
    torch.manual_seed(75)
    mix = torch.randn(2, 384)
    native = torch.randn(4, 2, 384)
    labels = train.ordinary_targets(native, mix)
    assert torch.equal(labels[:3], native[:3])
    assert torch.equal(labels[3], mix - ((native[0] + native[1]) + native[2]))
    native[3].add_(100)
    assert torch.equal(labels, train.ordinary_targets(native, mix))
    target = torch.randn(5, 2, 384)
    out = torch.randn_like(target, requires_grad=True)
    scales = torch.ones(5)
    reference, distilled = [train.loss_for_arm(out, target, labels, scales, role) for role in train.RECIPE.arms]
    grad_ref, grad_student = [torch.autograd.grad(loss, out)[0] for loss in (reference, distilled)]
    assert torch.equal(grad_ref[4], grad_student[4])
    assert not torch.equal(grad_ref[:4], grad_student[:4])
    expected = (out[:4].detach() - .5 * (target[:4] + labels)) * (2 / out.numel())
    torch.testing.assert_close(grad_student[:4], expected)


def test_paired_joint_teacher_resume_and_endpoint(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(76)
    dims = dict(band_width=16, global_width=16, layers=1, feature_n_fft=1024)
    parents = nn.ModuleDict({"drums": SpecialistSeparator(source="drums", waveform_basis=0, **dims),
                             "bass": SpecialistSeparator(source="bass", **dims),
                             "vocals": BandSeparator(sources=("vocals",), **dims)}).eval().requires_grad_(False)
    for child in parents.values():
        child.provenance["training_updates"] = 40
    identities = {s: checkpoint.state_sha256(child.state_dict()) for s, child in parents.items()}
    base = checkpoint.state_sha256(parents.state_dict())
    addr = [dict(id="a", offset=0, auxiliary=k) for k in ("solo", "absent")]
    p = {"child_state_sha256": identities, "fit_device": "cpu", "schedule": addr}
    wave = {s: torch.randn(2, 1536) * .02 for s in ("drums", "bass", "vocals", "other")}
    wave["mixture"] = sum(wave.values())
    path = tmp_path / "paired.pt"
    offline = (nn.Identity(), lambda _m, x, **kw: torch.stack((.1*x, .5*x, .1*x, .3*x), dim=1))
    original, opt = paired.new_students(parents, **train.OPTIONS)
    first = train.update(original, opt, parents, offline, wave, 256, "solo", "cpu")
    history = [dict(address=addr[0], **first)]
    sha = paired.save_step(path, original, opt, identities, base, "d"*64, train.TARGET, 2, history, **train.OPTIONS)
    with pytest.raises(ValueError):
        train.load_endpoint(parents, path, sha, "distilled")
    clone, opt_clone = paired.new_students(parents, **train.OPTIONS)
    assert train.restore(path, clone, opt_clone, parents, p, "d"*64) == history
    step = train.update(original, opt, parents, offline, wave, 256, "absent", "cpu")
    assert step == train.update(clone, opt_clone, parents, offline, wave, 256, "absent", "cpu")
    history.append(dict(address=addr[1], **step))
    digest = paired.save_step(path, original, opt, identities, base, "d"*64, train.TARGET, 2, history, **train.OPTIONS)
    assert checkpoint.state_sha256(parents.state_dict()) == base
    assert checkpoint.state_sha256(original["reference"].state_dict()) != checkpoint.state_sha256(original["distilled"].state_dict())
    for role in train.RECIPE.arms:
        deployed = train.load_endpoint(parents, path, digest, role)
        assert checkpoint.state_sha256(deployed.state_dict()) == checkpoint.state_sha256(clone[role].state_dict())
        assert all(child.provenance["joint_teacher_heads"]["arm"] == role for child in deployed.values())
    with pytest.raises(ValueError):
        train.load_endpoint(parents, path, "0"*64, "distilled")
