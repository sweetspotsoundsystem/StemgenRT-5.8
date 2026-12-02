"""Polarity and channel-exchange targets and matched single-pass vocal students."""
import copy

import torch

from . import bass_mask_pilot as paired, checkpoint
from .banded import BandSeparator
from .mask_teacher_training import render

RECIPE = paired.PairedHeadRecipe("vocal-stereo-and-polarity-teacher-v1", ("reference","distilled"), ("four_views",))
TRANSFORMS = ((False,False), (True,False), (False,True), (True,True))


def transform(audio, invert, exchange):
    if audio.ndim < 2 or audio.shape[-2] != 2:
        raise ValueError("Require aligned stereo audio")
    stereo = audio.flip(-2) if exchange else audio
    return -stereo if invert else stereo


@torch.no_grad()
def projected_views(model, audio, warm):
    """Return physically aligned predictions after undoing each self-inverse transform."""
    views = []
    for invert, exchange in TRANSFORMS:
        signal = transform(audio, invert, exchange)
        views.append(transform(render(model, signal, warm), invert, exchange))
    a,b,c,d = views
    return {"filtered":a, "polarity":.5*(a+b), "exchange":.5*(a+c),
            "group":(.25*a+.25*b)+(.25*c+.25*d)}


def head_parameters(model):
    if type(model) is not BandSeparator or model.sources != ("vocals",):
        raise ValueError("Require an independent banded vocal specialist")
    return {k:v for k,v in model.named_parameters() if k.startswith("backbone.mask_heads.")}


OPTIONS = {"recipe":RECIPE, "parameters":head_parameters}


def predictions(voices, fixed, mixture):
    ordinary_other = mixture[:2] - (fixed + voices[:2])
    return torch.stack((voices[0], ordinary_other[0], voices[1], ordinary_other[1], voices[2], voices[3]))


def objective(outputs, truth, teacher, scales):
    if outputs.shape!=truth.shape or teacher.shape!=truth.shape or len(scales)!=6 or teacher.requires_grad:
        raise ValueError("Require six aligned reference and detached teacher waveforms")
    true = paired.errors(outputs,truth)
    teach = paired.errors(outputs[:4],teacher[:4])
    terms = torch.cat((.5*(true[:4]+teach),true[4:])) / scales.detach()
    return torch.dot(terms,terms.new_tensor([.30,.30,.10,.10,.10,.10]))


def deploy(parent, peers, path, digest, arm):
    if arm not in RECIPE.arms or checkpoint.file_sha256(path)!=digest:
        raise ValueError("The vocal teacher checkpoint or requested student arm differs")
    state = paired.validated_payload(torch.load(path,map_location="cpu",weights_only=True),recipe=RECIPE)
    if (state["step"]!=state["steps"] or state["parents"]!=peers
            or checkpoint.state_sha256(parent.state_dict())!=state["base_state_sha256"]
            or peers.get("vocals")!=state["base_state_sha256"]):
        raise ValueError("Require a completed matched update sequence and its original specialist states")
    student=copy.deepcopy(parent).eval().requires_grad_(False)
    paired.apply_heads(student,state["arms"][arm]["parameters"],parameters=head_parameters)
    before=parent.provenance["training_updates"]
    student.provenance={**checkpoint._raw_provenance(parent.provenance),"parent_training_updates":before,
        "training_updates":before+state["step"],"vocal_symmetry_student":{"arm":arm,"updates":state["step"],
            "teacher_views":4 if arm=="distilled" else 1,"parents":peers,"paired_sha256":digest,"plan_sha256":state["plan_sha256"]}}
    return student
