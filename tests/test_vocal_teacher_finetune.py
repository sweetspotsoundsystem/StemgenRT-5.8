from dataclasses import replace
import json
from pathlib import Path

import pytest
import torch

from stemgenrt import losses, teacher
from stemgenrt._losses.teacher import contribution
from stemgenrt.banded import BandSeparator
from stemgenrt.trainer import TrainingConfig


def test_matched_full_voice_recipes_and_teacher_source():
    configs = Path(__file__).resolve().parents[1] / "configs"
    ref, child = [TrainingConfig(**json.loads((configs / f"vocals-offline-teacher-{arm}.json").read_text())).validate()
                  for arm in ("reference", "distilled")]
    assert replace(child, teacher_coefficient=0., teacher_checkpoint=None) == ref
    assert child.model_family == "banded" and child.target_source == "vocals"
    assert child.steps * child.batch_size == 1024 and child.teacher_coefficient == 1.
    for changes in ({"target_source":None}, {"model_family":"compact"}, {"teacher_checkpoint":None}):
        with pytest.raises(ValueError):
            replace(child, **changes).validate()


def test_single_vocal_teacher_scalar_and_gradient_equal_selected_joint():
    rng = torch.Generator().manual_seed(746)
    shape = (2,4,2,losses.WINDOW+3)
    truth = torch.randn(shape,generator=rng)*.04
    truth[1,2]=0.
    labels = torch.randn(shape,generator=rng)*.07
    mixture=truth.sum(1)
    joint=torch.randn(shape,generator=rng).requires_grad_()
    solo=joint.detach()[:,2:3].clone().requires_grad_()
    t1=contribution(joint,labels,truth,mixture,losses.prepare_reduction(truth),target_source="vocals")
    t2=contribution(solo,labels[:,2:3],truth[:,2:3],mixture,losses.prepare_reduction(truth[:,2:3]))
    torch.testing.assert_close(t1.total,t2.total)
    g1,g2=torch.autograd.grad(t1.total,joint)[0],torch.autograd.grad(t2.total,solo)[0]
    torch.testing.assert_close(g1[:,2:3],g2)
    assert g2[1].count_nonzero()==0 and g2[...,losses.WINDOW:].count_nonzero()==0


def test_capture_replay_selects_only_the_teacher_vocal():
    torch.manual_seed(49)
    model=BandSeparator(band_width=16,global_width=16,layers=1)
    targets=torch.randn(16,4,2,44416)*.015
    mixture=targets.sum(1)
    labels=torch.randn(16,4,2,44288)*.03
    def gradients(wav):
        model.zero_grad(set_to_none=True)
        row=losses.accumulate_group(model,mixture,targets,group="ordinary",microbatch=4,warmup_samples=128,
                                    extra_ordinary_primary_sdr_weight=.2,target_source="vocals",
                                    teacher_coefficient=1.,teacher_targets=wav)
        return row["teacher_loss_unweighted"],[p.grad.clone() for p in model.parameters() if p.grad is not None]
    actual,baseline=gradients(labels)
    altered=labels.clone();altered[:,0]+=10.;altered[:,1]-=8.;altered[:,3]*=7.
    ignored,grads=gradients(altered)
    assert actual==ignored and all(torch.equal(a,b) for a,b in zip(baseline,grads,strict=True))
    altered[:,2]+=.25
    changed,grads=gradients(altered)
    assert changed>actual and any(not torch.equal(a,b) for a,b in zip(baseline,grads,strict=True))


def test_training_manifest_excludes_the_artist_and_renamed_mixtures(tmp_path):
    from scripts.prepare_vocal_teacher_manifest import training_manifest
    tracks=[]
    for name,digest in (("The North - One","a"),("North - Two","b"),("Alias - Copy","a"),("Remaining - Song","c")):
        tracks.append({"name":name,"root_id":"music","files":{"mixture":{"sha256":digest*64}}})
    f=tmp_path/"train.json"
    f.write_text(json.dumps({"split":"train","roots":[{"id":"music","path":"."}],"tracks":tracks}))
    out=training_manifest(f,["North"])
    assert [t["name"] for t in out["tracks"]]==["Remaining - Song"]
    assert Path(out["roots"][0]["path"])==tmp_path
