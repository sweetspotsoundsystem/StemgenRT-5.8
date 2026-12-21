import pytest
import torch

from stemgenrt import native_mask_distillation as model


def test_native_teacher_loss_uses_the_direction_and_matches_guard_anchors():
    original=torch.zeros(3,2,255)
    teacher=torch.full((2,255),.02)
    refs=original.clone()
    waves=torch.ones_like(original)
    misc=torch.zeros_like(teacher)
    pred=original.clone()
    sup,anchor,imitate,guard=model.loss_terms(pred,original,teacher,refs,waves,misc,misc,waves[0])
    assert sup==anchor==guard==0
    assert imitate>0
    pred[0]=teacher
    changed,frozen,student,protected=model.loss_terms(pred,original,teacher,refs,waves,misc,misc,waves[0])
    assert changed>0 and frozen>0 and student==protected==0
    pred[1]=.003
    assert model.loss_terms(pred,original,teacher,refs,waves,misc,misc,waves[0])[-1]>0


def test_native_mask_training_requires_the_gpu():
    base=torch.nn.Linear(1,1)
    with pytest.raises(RuntimeError,match="CUDA"):
        model.step({"fit_device":"cuda","stop_files":[]},{},base,{}, {},{},set())
